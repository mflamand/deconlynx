#pragma once
#include <stddef.h>

/* Shared allocator contract, without the C-only imaging and FFT headers. */
#define FIM_ALIGNMENT 64UL
#ifdef __cplusplus
extern "C" {
#endif
void *fim_malloc(size_t n);
void fim_free(void *p);
#ifdef __cplusplus
}
#endif
