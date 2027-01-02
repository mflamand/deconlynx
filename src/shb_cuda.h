#pragma once
#include "tile_plan.h"
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#ifdef __cplusplus
extern "C" {
#endif
// C entry points use the same checked budget as CUDA allocation.
size_t dw_cuda_budget(size_t available);
typedef struct dw_gpu dw_gpu;
typedef struct dw_profile dw_profile;
dw_profile *gpu_profile_begin(FILE *);
void gpu_profile_mark(dw_profile *,const char *);
void gpu_profile_end(dw_profile *,int readback);
int gpu_probe(void);
typedef struct dw_gpu_plans dw_gpu_plans;
typedef struct dw_assembly dw_assembly;
dw_assembly *gpu_assembly_new(int64_t,int64_t,int64_t,size_t,FILE *);
dw_assembly *gpu_plan_assembly(int64_t,int64_t,int64_t,size_t,size_t,size_t *,FILE *);
void gpu_assembly_weights(dw_assembly *,const int64_t *,const int64_t *);
void gpu_assembly_add(dw_assembly *,const dw_gpu_plans *,const int64_t *,const int64_t *,
                      float offset,int previous,int profile);
/* Finish consumes the handle. Discard clears an unfinished slot without output. */
void gpu_assembly_finish(dw_assembly *,const char *);
void gpu_assembly_discard(dw_assembly **);
typedef struct dw_fft_choices dw_fft_choices;
void gpu_free_choices(dw_fft_choices **);
/* Value returned to the C loop after FFT, budget and tile validation.
 * Only dimensions and storage flags cross this boundary, never owners. */
typedef struct { int64_t a,b,c; int weighted,layout; } dw_execution_plan;
int gpu_plan_execution(dw_execution_plan *,dw_fft_choices **,dw_gpu_plans **,
                       int64_t,int64_t,int64_t,int,int,size_t,int,int,int,FILE *);
void gpu_fft_image(dw_fft_choices **,int64_t,int64_t,int64_t,int);
/* With a non-null timing result, preflight a shape against a layout budget.
 * Otherwise apply its cached choice at execution, checking live memory. */
size_t gpu_choose_grid(dw_fft_choices **,dw_gpu_plans **,int64_t,int64_t,int64_t,
                       int64_t *,int64_t *,int64_t *,int,size_t,double *,FILE *,int *shared);
void gpu_release_plans(dw_gpu_plans **);
typedef struct {
    const float *data;
    int64_t m,n,p;
} dw_psf_key;
/* Try actual combined cache allocations for a whole image only. A fitting
 * plan stays resident until the SHB call; a failed trial leaves no storage. */
size_t gpu_try_spectrum(dw_gpu_plans **,int64_t,int64_t,int64_t,
                        int64_t,int64_t,int64_t,int,int,dw_psf_key,
                        size_t,double *,FILE *);
int gpu_has_spectrum(const dw_gpu_plans *);
int gpu_psf_hit(const dw_gpu_plans *,int64_t,int64_t,int64_t,dw_psf_key);
size_t gpu_free_bytes(void);
/* NULL slot for preflight; otherwise reuse or recheck the live fixed grid. */
size_t gpu_fixed_grid(dw_gpu_plans **,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,
                      int,size_t,int *shared);
dw_gpu *gpu_start(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,
                  const float *,const float *,float flat_value,int,const void *,dw_psf_key,int psf_hit,
                  dw_gpu_plans **,FILE *,dw_profile *,int shared);
double gpu_step(dw_gpu *,double,float,int,int,dw_profile *);
void gpu_read(dw_gpu *,float *,int);
void gpu_read_cropped(dw_gpu *,float *,int previous);
#ifdef __cplusplus
}
#endif
