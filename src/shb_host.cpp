#include "shb_host.h"
#include "backend.h"
#include "host_volume.hpp"
#include <cstdio>
#include <cstdlib>
#include <utility>

using deconlynx::VolumeShape;

// Null probes represent a disabled or unbuilt backend. Probe lazily: a
// working CUDA installation should not require loading an OpenCL driver.
struct BackendSelector {
    static DwBackend select(BackendCapabilities &caps,int requested,
                            DwCudaProbe cuda,DwClProbe opencl) {
        caps={0,-1,0,0};
        if(requested<0 && cuda && (caps.cuda_ready=cuda())>0)
            return DW_BACKEND_CUDA;
        if(opencl && (caps.opencl_index=opencl(requested,1))>=0)
            return DW_BACKEND_OPENCL;
        return DW_BACKEND_CPU;
    }
};

DwBackend dw_select_backend(BackendCapabilities *caps,int requested,
                            DwCudaProbe cuda,DwClProbe opencl)
{
    return BackendSelector::select(*caps,requested,cuda,opencl);
}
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
    dw_execution_plan plan{};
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
        const auto &d=plan;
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

// One session per invocation. The run owns the workspace and assembly;
// they must outlive this frame when the result is a resident tile.
struct DeconvolutionSession {
    dw_host_volume current,previous,weights,scratch;
    ShbState state;
    dw_shb_volumes volumes{&current,&previous,&weights,&scratch,this};
#ifdef DW_CUDA
    CudaShbEngine cuda;
#endif
    DeconvolutionSession()=default;
    DeconvolutionSession(const DeconvolutionSession &)=delete;
    DeconvolutionSession &operator=(const DeconvolutionSession &)=delete;
    // All engines share the same ordering. The kernel rotates its own
    // estimates; observers never need to know which allocation is current.
    template<class Step,class Observe>
    void iterate(_dw_opts *options,int interval,bool benchmark,Step step,Observe observe) {
        int index,dump;
        while((index=state.monitor.next(interval,dump))>=0) {
            if(dump) observe(index,0.0f,true);
            float error=step(state.momentum());
            ++state.completed;
            state.monitor.report(options,error);
            if(benchmark) observe(index,error,false);
        }
    }
    float *execute(ShbCpuKernel *,_dw_opts *,int64_t,int64_t,int64_t,
                   float **,float **,int,bool,bool);
};

#ifdef DW_CUDA
int dw_shb_plan(DeconvolutionSession *session,const ShbCudaConfig *job,
                int64_t *a,int64_t *b,int64_t *c)
{
    auto &engine=session->cuda;
    engine.job=*job;
    auto &d=engine.plan;
    d={*a,*b,*c,0,0};
    if(!gpu_plan_execution(&d,job->choices,job->plans,job->m,job->n,job->p,
        job->quality,job->automatic,job->budget,job->tiles,job->padding,
        job->resident,job->log)) return 0;
    *a=d.a; *b=d.b; *c=d.c;
    return 1;
}

void dw_shb_start(DeconvolutionSession *session,const float *im,const float *x,
                  float flat,const void *spectrum,dw_psf_key key,int hit)
{
    auto &engine=session->cuda;
    const auto &job=engine.job;
    const auto &d=engine.plan;
    engine.params=session->state.parameters;
    engine.monitor=&session->state.monitor;
    if(job.profiling) engine.monitor->profile=gpu_profile_begin(job.log);
    engine.gpu=gpu_start(job.m,job.n,job.p,d.a,d.b,d.c,im,x,flat,
        d.weighted,spectrum,key,hit,job.plans,job.log,engine.monitor->profile,d.layout);
}
#endif

// Keep the existing deconvolve_shb C ABI. Each invocation (including a
// single tile) has a stack frame that releases its images on every return.
extern "C" float *deconvolve_shb(float *im,int64_t m,int64_t n,int64_t p,
                                 float *psf,int64_t a,int64_t b,int64_t c,
                                 struct _dw_opts *options)
{
    DeconvolutionSession session;
    return dw_shb_run(im,m,n,p,psf,a,b,c,options,&session.volumes);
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

void dw_shb_configure(DeconvolutionSession *session,const ShbParameters *p)
{
    auto *state=&session->state;
    // Same initial history as dw_iterator_new, without a heap allocation.
    state->parameters=*p;
    state->monitor.iterator={1,1,-1,p->limit,p->relative,p->absolute,p->stop};
}

void dw_shb_cl_execute(OpenClShbEngine *engine,_dw_opts *options,const ShbParameters *p)
{
    DeconvolutionSession session;
    dw_shb_configure(&session,p);
    session.iterate(options,engine->interval,engine->benchmark,
        [&](double alpha){ return engine->step(engine->job,alpha); },
        [&](int index,float error,bool dump){
            engine->observe(engine->job,index,error,dump);
        });
}

struct CpuShbEngine {
    dw_shb_volumes &v;
    ShbCpuKernel *kernel;
    int64_t a,b,c;

    float step(float **x,float **xp,double alpha) {
        const auto &p=v.session->state.parameters;
        float *next=nullptr;
        float error=dw_shb_cpu_update(kernel,&p,*x,*xp,alpha,&next);
        // Only replace xp after the FFT has consumed its extrapolated data.
        dw_host_take(v.previous,next,a,b,c);
        v.session->state.rotate(v,x,xp);
        if(p.positive) dw_shb_project(*x,dw_host_count(a,b,c),p.background);
        return error;
    }
};

float *DeconvolutionSession::execute(ShbCpuKernel *kernel,_dw_opts *options,
    int64_t a,int64_t b,int64_t c,float **x,float **xp,int interval,
    bool benchmark,bool latest)
{
    CpuShbEngine cpu{volumes,kernel,a,b,c};
    iterate(options,interval,benchmark,[&](double alpha) {
#ifdef DW_CUDA
        if(cuda.gpu) return static_cast<float>(cuda.step(alpha));
#endif
        float error=cpu.step(x,xp,alpha);
        dw_shb_dot(kernel);
        return error;
    },[&](int index,float error,bool dump) {
#ifdef DW_CUDA
        if(cuda.gpu) gpu_read(cuda.gpu,*x,0);
#endif
        if(dump) dw_shb_dump(kernel,&volumes,*x,index);
        else dw_shb_benchmark(kernel,*x,index,error);
    });
#ifdef DW_CUDA
    if(cuda.gpu) return cuda.finish(volumes,*x);
#endif
    // Selecting legacy output does not advance the update counter.
    if(!latest) state.rotate(volumes,x,xp);
    return nullptr;
}

float *dw_shb_execute(DeconvolutionSession *session,ShbCpuKernel *kernel,
    _dw_opts *options,int64_t a,int64_t b,int64_t c,float **x,float **xp,
    int interval,int benchmark,int latest)
{
    return session->execute(kernel,options,a,b,c,x,xp,interval,benchmark,latest);
}
