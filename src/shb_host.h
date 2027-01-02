#pragma once
#include <stdint.h>
#include <stddef.h>
#include "shb_iteration.h"
#ifdef DW_CUDA
#include "shb_cuda.h"
typedef struct CudaShbEngine CudaShbEngine;
typedef struct {
    int64_t m,n,p;
    dw_execution_plan plan;
    dw_gpu_plans **plans;
    FILE *log;
    int profiling,latest,resident,full;
} ShbCudaConfig;
#endif

/* Private bridge: the C++ entry point owns these slots on its stack. C
 * borrows their data for the numerical loop, never the owners themselves. */
struct _dw_opts;
typedef struct dw_host_volume dw_host_volume;
typedef struct ShbState ShbState;
typedef struct {
    dw_host_volume *current,*previous,*weights,*scratch;
    ShbState *state;
} dw_shb_volumes;

#ifdef __cplusplus
extern "C" {
#endif
float *dw_shb_run(float *,int64_t,int64_t,int64_t,float *,int64_t,int64_t,int64_t,
                  struct _dw_opts *,dw_shb_volumes *);
size_t dw_host_count(int64_t,int64_t,int64_t);
float *dw_host_alloc(dw_host_volume *,int64_t,int64_t,int64_t);
/* Consumes a new FIM allocation, replacing the slot's previous contents. */
float *dw_host_take(dw_host_volume *,float *,int64_t,int64_t,int64_t);
float *dw_host_release(dw_host_volume *);
void dw_host_reset(dw_host_volume *);
void dw_shb_configure(ShbState *,const ShbParameters *);
int dw_shb_next(ShbState *,int dump_interval,int *dump);
void dw_shb_report(ShbState *,struct _dw_opts *,float);
double dw_shb_alpha(const ShbState *);
typedef struct ShbCpuKernel ShbCpuKernel;
float dw_shb_cpu_step(dw_shb_volumes *,ShbCpuKernel *,int64_t,int64_t,int64_t,
                      float **,float **,double);
float dw_shb_cpu_update(ShbCpuKernel *,const ShbParameters *,const float *,
                        float *,double,float **);
void dw_shb_project(float *,size_t,float);
void dw_shb_previous(dw_shb_volumes *,float **,float **);
#ifdef DW_CUDA
CudaShbEngine *dw_shb_start(ShbState *,const ShbCudaConfig *,const float *,
    const float *,float,const void *,dw_psf_key,int);
double dw_shb_step(CudaShbEngine *,double);
void dw_shb_snapshot(CudaShbEngine *,float *);
float *dw_shb_finish(CudaShbEngine *,dw_shb_volumes *,float **);
#endif
#ifdef __cplusplus
}
#endif
