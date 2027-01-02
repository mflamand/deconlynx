#pragma once
#include <stdint.h>
#include <stddef.h>
#include "shb_iteration.h"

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
dw_iterator_t *dw_shb_configure(ShbState *,const ShbParameters *);
double dw_shb_alpha(const ShbState *);
void dw_shb_advance(dw_shb_volumes *,float **,float **);
void dw_shb_previous(dw_shb_volumes *,float **,float **);
#ifdef __cplusplus
}
#endif
