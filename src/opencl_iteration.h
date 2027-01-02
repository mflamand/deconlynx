#pragma once
#include "dw.h"
#include "cl_util.h"
#include "shb_host.h"

// The hybrid method borrows host estimates, the resident method borrows
// device estimates. No transfer is required unless diagnostics are enabled.
typedef struct {
    dw_opts *s;
    ftif_t *ftif;
    clu_env_t *clu;
    int64_t m,n,p,a,b,c;
    fimcl_t *psf;
    float *im,*weights,*x,*xp;
    fimcl_t *image_gpu,*weights_gpu,*current,*previous;
} OpenClJob;

static void cl_observe(void *opaque,int index,float error,int dump)
{
    OpenClJob *j=opaque;
    float *x=j->current?fimcl_download(j->current):j->x;
    if(dump) {
        float *crop=fim_subregion(x,j->a,j->b,j->c,j->m,j->n,j->p);
        char *name=gen_iterdump_name(j->s,index);
        if(j->s->outFormat==32)
            fim_tiff_write_float(j->ftif,name,crop,NULL,j->m,j->n,j->p);
        else fim_tiff_write(j->ftif,name,crop,NULL,j->m,j->n,j->p);
        free(name);
        fim_free(crop);
    } else {
        benchmark_write(j->s,index,error,x,j->m,j->n,j->p,j->a,j->b,j->c);
    }
    if(j->current) fim_free(x);
}

static void cl_iterate(OpenClJob *job,float (*step)(void *,double))
{
    dw_opts *s=job->s;
    // OpenCL historically had no additional alphamax cap. Eq. 10 is < 1.
    const ShbParameters params={s->bg,1.0f,s->positivity,s->metric,s->iter_type,
        s->iter_type==DW_ITER_FIXED?s->nIter:s->maxiter,s->err_abs,s->err_rel};
    OpenClShbEngine engine={job,step,cl_observe,s->iterdump,s->tsv!=NULL};
    dw_shb_cl_execute(&engine,s,&params);
}
