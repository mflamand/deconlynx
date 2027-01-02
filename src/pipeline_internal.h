#pragma once
// Private bridge between C17 kernels and the C++20 image-level stages.
// Include after dw.h and fim.h; these types do not form the public ABI.
#ifdef __cplusplus
extern "C" {
#endif
void profile_host(dw_opts *,struct timespec *,const char *);
typedef struct ImageSource ImageSource;
ImageSource *dw_source_open(dw_opts *,int64_t *,int64_t *,int64_t *);
float *dw_source_read(ImageSource *,int64_t *);
ttags *dw_source_tags(ImageSource *,ftif_t *);
void dw_source_close(ImageSource *);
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
