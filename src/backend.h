#pragma once
#include <stdint.h>

/* A capability probe never starts a reconstruction. OpenCL reports total
 * bytes and the per-object limit, not a reliable free-memory estimate. */
typedef struct {
    int cuda_ready;
    int opencl_index; /* -1 if not probed or unavailable */
    uint64_t global_bytes,max_object_bytes;
} BackendCapabilities;
