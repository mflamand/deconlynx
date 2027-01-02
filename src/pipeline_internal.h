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
#ifdef __cplusplus
}
#endif
