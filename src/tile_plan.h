#pragma once
#include <stdint.h>
#include <stddef.h>

/* Stack storage shared with the C tiling loop. The C++ planner owns the
 * rules for shape reuse, work estimates and the serial peak. No handles
 * or tile pointers survive the lifetime of the geometry being evaluated. */
typedef struct {
    int64_t x,y;
    double ms;
} dw_tile_cost;
typedef struct {
    int64_t width,height,depth;
    int side,overlap,tiles;
    size_t budget,peak;
    int unique,visited,untimed;
    double score;
    dw_tile_cost shapes[32];
} dw_tile_plan;

#ifdef __cplusplus
extern "C" {
#endif
int gpu_tile_repeat(dw_tile_plan *,int64_t,int64_t);
void gpu_tile_measure(dw_tile_plan *,int64_t,int64_t,size_t,double);
int gpu_tiles_fit(const dw_tile_plan *);
#ifdef __cplusplus
}
#endif
