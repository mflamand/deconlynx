#pragma once
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct OpenClBuffers OpenClBuffers;
typedef struct OpenClContext OpenClContext;
/* Store a preference, not executable FFT plans or arbitrary dimensions. */
typedef struct {
    size_t image[3], base[3], smooth[3];
    int device, bq;
} ClGridRequest;
typedef enum { CL_GRID_LOOKUP, CL_GRID_SAVE, CL_GRID_DROP } ClGridAction;
int dw_cl_grid_cache(const ClGridRequest *,cl_device_id,int,ClGridAction);
typedef struct { cl_kernel kernel; cl_program program; } clu_kernel_t;
OpenClContext *dw_cl_adopt(cl_context,cl_device_id,cl_command_queue *,OpenClBuffers **,cl_int *);
clu_kernel_t *dw_cl_kernel(OpenClContext *);
void dw_cl_close(OpenClContext *);
void dw_cl_plan_take(OpenClContext *,void *,void (*)(void *));
cl_mem dw_cl_buffer(OpenClBuffers *,cl_context,cl_mem_flags,size_t,void *,cl_int *);
cl_int dw_cl_release(OpenClBuffers *,cl_mem);
#ifdef __cplusplus
}
#endif
