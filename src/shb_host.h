#pragma once
#include <stdint.h>
#include <stddef.h>
#include "shb_iteration.h"
#ifdef DW_CUDA
#include "shb_cuda.h"
typedef struct CudaShbEngine CudaShbEngine;
typedef struct {
    int64_t m,n,p;
    dw_fft_choices **choices;
    int quality,automatic,tiles,padding;
    size_t budget;
    dw_gpu_plans **plans;
    FILE *log;
    int profiling,latest,resident,full;
} ShbCudaConfig;
#endif

/* Private bridge: the C++ entry point owns these slots on its stack. C
 * borrows their data for the numerical loop, never the owners themselves. */
struct _dw_opts;
typedef struct dw_host_volume dw_host_volume;
typedef struct DeconvolutionSession DeconvolutionSession;
typedef struct {
    dw_host_volume *current,*previous,*weights,*scratch;
    DeconvolutionSession *session;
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
void dw_shb_configure(DeconvolutionSession *,const ShbParameters *);
/* OpenCL kernels stay in C. Only the update and optional observation cross
 * this boundary, keeping CPU-only builds free of OpenCL dependencies. */
typedef struct {
    void *job;
    float (*step)(void *,double);
    void (*observe)(void *,int,float,int);
    int interval,benchmark;
} OpenClShbEngine;
void dw_shb_cl_execute(OpenClShbEngine *,struct _dw_opts *,const ShbParameters *);
typedef struct ShbCpuKernel ShbCpuKernel;
void dw_shb_dump(ShbCpuKernel *,dw_shb_volumes *,float *,int);
void dw_shb_benchmark(ShbCpuKernel *,float *,int,float);
void dw_shb_dot(ShbCpuKernel *);
float *dw_shb_execute(DeconvolutionSession *,ShbCpuKernel *,struct _dw_opts *,
    int64_t,int64_t,int64_t,float **,float **,int,int,int);
float dw_shb_cpu_update(ShbCpuKernel *,const ShbParameters *,const float *,
                        float *,double,float **);
void dw_shb_project(float *,size_t,float);
#ifdef DW_CUDA
int dw_shb_plan(DeconvolutionSession *,const ShbCudaConfig *,int64_t *,int64_t *,int64_t *);
void dw_shb_start(DeconvolutionSession *,const float *,const float *,float,
                  const void *,dw_psf_key,int);
#endif
#ifdef __cplusplus
}
#endif
