#pragma once
// Private bridge between C17 kernels and the C++20 image-level stages.
// Include after dw.h and fim.h; these types do not form the public ABI.
#ifdef __cplusplus
extern "C" {
#endif
void dw_job_begin(dw_opts *,struct timespec *);
void dw_job_end(dw_opts *,struct timespec *,int,int,int);
void dw_print_warning(FILE *);
int dw_validate_pixels(dw_opts *,float *,int64_t,int64_t,int64_t);
int flatfieldCorrection(dw_opts *,float *,int64_t,int64_t,int64_t);
void prefilter(dw_opts *,float *,int64_t,int64_t,int64_t,float *,int64_t,int64_t,int64_t);
int deconvolve_tiles(int64_t,int64_t,int64_t,float *,int64_t,int64_t,int64_t,dw_opts *);
#ifdef DW_CUDA
int cuda_layout(dw_opts *,int64_t,int64_t,int64_t,float *,int64_t,int64_t,int64_t);
#endif
float scaling_for_u16(const float *,size_t);
double get_nbg(float *,size_t,float);
int npyfilename(const char *);
int raw_to_npio(const char *,const char *,uint32_t,uint32_t,uint32_t,int,float);
void dw_write_raw(dw_opts *,ftif_t *,const char *,int64_t,int64_t,int64_t);
void profile_host(dw_opts *,struct timespec *,const char *);
void fsetzeros(const char *,size_t);
#ifdef DW_CUDA
struct dw_assembly *try_assembly(dw_opts *,tiling *,const float *,int64_t,int64_t,int64_t);
#endif
int fits_global_psf(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int);
void dw_schedule_tiles(dw_opts *,tiling *,ftif_t *,const char *,const char *,
                       float *,int64_t,int64_t,int64_t);
float *psf_autocrop(float *,int64_t *,int64_t *,int64_t *,int64_t,int64_t,int64_t,dw_opts *);
float *prepare_psf(dw_opts *,int64_t,int64_t,int64_t,int64_t *,int64_t *,int64_t *);
float *dw_tile_psf(dw_opts *,const float *,int64_t,int64_t,int64_t,int64_t *,int64_t *,int64_t *);
#ifdef __cplusplus
}
#endif
