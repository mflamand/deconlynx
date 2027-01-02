#include "shb_host.h"
#include "host_volume.hpp"
#include <cstdio>
#include <cstdlib>

using deconlynx::VolumeShape;
struct dw_host_volume { deconlynx::HostVolume<float> image; };

struct ShbState {
    int completed=0;
    dw_iterator_t iterator{};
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

dw_iterator_t *dw_shb_configure(ShbState *state,const ShbParameters *p)
{
    // Same initial history as dw_iterator_new, without a heap allocation.
    state->parameters=*p;
    state->iterator={1,1,-1,p->limit,p->relative,p->absolute,p->stop};
    return &state->iterator;
}

double dw_shb_alpha(const ShbState *state)
{
    return state->momentum();
}

void dw_shb_advance(dw_shb_volumes *v,float **x,float **xp)
{
    // CUDA already rotated device pointers; never swap its diagnostic buffer.
    if(x) v->state->rotate(*v,x,xp);
    ++v->state->completed;
}

void dw_shb_previous(dw_shb_volumes *v,float **x,float **xp)
{
    // Selecting legacy output is not another numerical update.
    v->state->rotate(*v,x,xp);
}
