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
OpenClBuffers *dw_cl_buffers_new(void);
cl_mem dw_cl_buffer(OpenClBuffers *,cl_context,cl_mem_flags,size_t,void *,cl_int *);
cl_int dw_cl_release(OpenClBuffers *,cl_mem);
void dw_cl_buffers_free(OpenClBuffers *);
#ifdef __cplusplus
}
#endif
