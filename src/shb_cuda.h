#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct dw_gpu dw_gpu;
size_t gpu_free_bytes(void);
size_t gpu_required(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,size_t);
dw_gpu *gpu_start(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,
                  const float *,const float *,const float *,const void *);
double gpu_step(dw_gpu *,double,float,int,int);
void gpu_read(dw_gpu *,float *,int);
void gpu_stop(dw_gpu *);
#ifdef __cplusplus
}
#endif
