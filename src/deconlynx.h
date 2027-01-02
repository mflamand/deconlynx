#pragma once
#ifdef __cplusplus
extern "C" {
#endif

// Packed X-fastest float data. Inputs are borrowed for the synchronous
// call; the caller must provide x*y*z values. Run only one job at a time.
typedef struct {
    const float *data;
    int x,y,z;
} dl_volume;

// Untiled BQ2 SHB. gpu=0 selects CPU; gpu=1 requests automatic selection.
// On success release *output with dl_free. Output shape equals image shape.
// Returns zero on success. Some legacy kernel errors remain process-fatal.
int dl_reconstruct(dl_volume image,dl_volume psf,int iterations,int gpu,float **output);
void dl_free(float *pixels);

#ifdef __cplusplus
}
#endif
