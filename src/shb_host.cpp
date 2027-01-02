#include "shb_host.h"
#include "host_volume.hpp"
#include <cstdio>
#include <cstdlib>
#include <utility>

using deconlynx::VolumeShape;
struct dw_host_volume { deconlynx::HostVolume<float> image; };

// The monitor owns only per-invocation progress and timing, never plans.
struct IterationMonitor {
    dw_iterator_t iterator{};
    int next(int interval,int &dump) {
        int i=dw_iterator_next(&iterator);
        dump=i>=0 && interval>0 && i%interval==0;
        return i;
    }
    void report(_dw_opts *options,float error) {
        dw_iterator_set_error(&iterator,error);
        dw_iterator_show(&iterator,options);
    }
#ifdef DW_CUDA
    dw_profile *profile=nullptr;
    void finish(bool readback) {
        gpu_profile_end(std::exchange(profile,nullptr),readback);
    }
    ~IterationMonitor() { if(profile) finish(false); }
#endif
};

#ifdef DW_CUDA
// Per-tile execution borrows the run's plans. The assembly still needs
// the selected device estimate after this engine goes out of scope.
struct CudaShbEngine {
    ShbCudaConfig job{};
    dw_gpu *gpu=nullptr;
    IterationMonitor *monitor=nullptr;
    ShbParameters params{};

    double step(double alpha) {
        return gpu_step(gpu,alpha,params.background,params.positive,
                        params.metric==DW_METRIC_IDIV,monitor->profile);
    }
    float *finish(dw_shb_volumes &v,float *&x) {
        gpu_profile_mark(monitor->profile,"iterations");
        float *out=nullptr;
        const auto &d=job.plan;
        // Iteration diagnostics always use current, but legacy final output
        // selects previous unless --cuda-latest was requested.
        if(job.resident) {
            std::fprintf(job.log,"CUDA final readback: resident tile\n");
        } else if(job.full) {
            if(!x) x=dw_host_alloc(v.current,d.a,d.b,d.c);
            gpu_read(gpu,x,!job.latest);
            std::fprintf(job.log,"CUDA final readback: padded %zu bytes\n",
                         dw_host_count(d.a,d.b,d.c)*sizeof(float));
        } else {
            out=dw_host_alloc(v.scratch,job.m,job.n,job.p);
            gpu_read_cropped(gpu,out,!job.latest);
            std::fprintf(job.log,"CUDA final readback: cropped %zu bytes\n",
                         dw_host_count(job.m,job.n,job.p)*sizeof(float));
        }
        monitor->finish(!job.resident);
        return out;
    }
};
#endif

struct ShbState {
#ifdef DW_CUDA
    CudaShbEngine cuda;
#endif
    int completed=0;
    IterationMonitor monitor;
    ShbParameters parameters{};
    double momentum() const {
        const float limit=parameters.alpha_max;
        // Eq. 10 uses the zero-based update index and double arithmetic.
        double a=(float(completed)-1.0)/(float(completed)+2.0);
        if(a<0) a=0;
        return a>limit ? limit : a;
    }
    void rotate(dw_shb_volumes &v,float **x,float **xp) {
        std::swap(v.current,v.previous);
        *x=v.current->image.data();
        *xp=v.previous->image.data();
    }
};

#ifdef DW_CUDA
CudaShbEngine *dw_shb_start(ShbState *state,const ShbCudaConfig *job,
    const float *im,const float *x,float flat,const void *spectrum,dw_psf_key key,int hit)
{
    auto &engine=state->cuda;
    engine.job=*job;
    engine.params=state->parameters;
    const auto &d=job->plan;
    engine.monitor=&state->monitor;
    if(job->profiling) state->monitor.profile=gpu_profile_begin(job->log);
    engine.gpu=gpu_start(job->m,job->n,job->p,d.a,d.b,d.c,im,x,flat,
        d.weighted,spectrum,key,hit,job->plans,job->log,state->monitor.profile,d.layout);
    return &engine;
}
double dw_shb_step(CudaShbEngine *engine,double alpha) { return engine->step(alpha); }
void dw_shb_snapshot(CudaShbEngine *engine,float *x) { gpu_read(engine->gpu,x,0); }
float *dw_shb_finish(CudaShbEngine *engine,dw_shb_volumes *v,float **x)
{
    return engine->finish(*v,*x);
}
#endif

// Keep the existing deconvolve_shb C ABI. Each invocation (including a
// single tile) has a stack frame that releases its images on every return.
extern "C" float *deconvolve_shb(float *im,int64_t m,int64_t n,int64_t p,
                                 float *psf,int64_t a,int64_t b,int64_t c,
                                 struct _dw_opts *options)
{
    dw_host_volume current,previous,weights,scratch;
    ShbState state;
    dw_shb_volumes volumes{&current,&previous,&weights,&scratch,&state};
    return dw_shb_run(im,m,n,p,psf,a,b,c,options,&volumes);
}

static VolumeShape checked(int64_t m,int64_t n,int64_t p)
{
    auto s=VolumeShape::from(m,n,p);
    if(!s.bytes<float>()){
        std::fprintf(stderr,"SHB: invalid or overflowing host volume dimensions\n");
        std::exit(EXIT_FAILURE);
    }
    return s;
}

size_t dw_host_count(int64_t m,int64_t n,int64_t p)
{
    return checked(m,n,p).volume();
}

float *dw_host_alloc(dw_host_volume *slot,int64_t m,int64_t n,int64_t p)
{
    if(!slot->image.allocate(checked(m,n,p))){
        std::fprintf(stderr,"SHB: cannot allocate host image in occupied slot\n");
        std::exit(EXIT_FAILURE);
    }
    return slot->image.data();
}

float *dw_host_take(dw_host_volume *slot,float *owned,int64_t m,int64_t n,int64_t p)
{
    deconlynx::HostVolume<float> next;
    if(!owned || owned==slot->image.data() || !next.take_fim(owned,checked(m,n,p))){
        std::fprintf(stderr,"SHB: invalid host image ownership transfer\n");
        std::exit(EXIT_FAILURE);
    }
    slot->image=std::move(next);
    return slot->image.data();
}

float *dw_host_release(dw_host_volume *slot) { return slot->image.release(); }
void dw_host_reset(dw_host_volume *slot) { slot->image.reset(); }

void dw_shb_configure(ShbState *state,const ShbParameters *p)
{
    // Same initial history as dw_iterator_new, without a heap allocation.
    state->parameters=*p;
    state->monitor.iterator={1,1,-1,p->limit,p->relative,p->absolute,p->stop};
}

int dw_shb_next(ShbState *state,int interval,int *dump)
{
    return state->monitor.next(interval,*dump);
}

void dw_shb_report(ShbState *state,_dw_opts *options,float error)
{
    // Both engines report once after rotating their own estimates.
    ++state->completed;
    state->monitor.report(options,error);
}

double dw_shb_alpha(const ShbState *state)
{
    return state->momentum();
}

struct CpuShbEngine {
    dw_shb_volumes &v;
    ShbCpuKernel *kernel;
    int64_t a,b,c;

    float step(float **x,float **xp,double alpha) {
        const auto &p=v.state->parameters;
        float *next=nullptr;
        float error=dw_shb_cpu_update(kernel,&p,*x,*xp,alpha,&next);
        // Only replace xp after the FFT has consumed its extrapolated data.
        dw_host_take(v.previous,next,a,b,c);
        v.state->rotate(v,x,xp);
        if(p.positive) dw_shb_project(*x,dw_host_count(a,b,c),p.background);
        return error;
    }
};

float dw_shb_cpu_step(dw_shb_volumes *v,ShbCpuKernel *kernel,
                      int64_t a,int64_t b,int64_t c,float **x,float **xp,double alpha)
{
    return CpuShbEngine{*v,kernel,a,b,c}.step(x,xp,alpha);
}

void dw_shb_previous(dw_shb_volumes *v,float **x,float **xp)
{
    // Selecting legacy output is not another numerical update.
    v->state->rotate(*v,x,xp);
}
