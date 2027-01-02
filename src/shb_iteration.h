#pragma once
/* Shared, dependency-free types for C solvers and the C++ SHB host. */
typedef enum {
    DW_METRIC_MSE, /* Mean Square Error */
    DW_METRIC_IDIV /* I-Divergence */
} dw_metric;

typedef enum {
    DW_ITER_ABS,
    DW_ITER_REL,
    DW_ITER_FIXED
} dw_iter_type;

typedef struct{
    float error; /* Current error */
    float lasterror; /* Last error */
    int iter; /* Current iteration */
    int niter; /* Max number of iterations */
    float relerror; /* Relative error to stop at */
    float abserror; /* Absolute error to stop at */
    dw_iter_type itertype; /* Stop condition class */
} dw_iterator_t;

/* Reuse the original stopping arithmetic and log formatting across solvers. */
struct _dw_opts;
#ifdef __cplusplus
extern "C" {
#endif
int dw_iterator_next(dw_iterator_t *);
void dw_iterator_set_error(dw_iterator_t *,float);
void dw_iterator_show(dw_iterator_t *,const struct _dw_opts *);
#ifdef __cplusplus
}
#endif

typedef struct {
    float background,alpha_max;
    int positive;
    dw_metric metric;
    dw_iter_type stop;
    int limit;
    float absolute,relative;
} ShbParameters;
