# DeconLynx Phase 5B validation

Native Windows, RTX PRO 4000 Blackwell, OpenCL device 0, driver 621.47,
VkFFT 1.3.4. These are single CLI wall times from successive development
builds, not controlled throughput estimates. Cache warmth and concurrent
host activity differed. No raw images or image paths are included.

## Full-stack checks (historical, before latest-only output)

Both 39-plane datasets used the same PSF, BQ 2, flat initialization, float
output, 10 threads, --noplan and --iter 3 with legacy output (estimate 2).
Four tiles used half-width cores with 192 px padding. CUDA used automatic
FFT selection. Numerical differences are relative to CPU in the same layout,
not to untiled CPU for every row. Grid, cropping and background policy can
differ between backends.

| Dimensions | Tiles | CPU s | Hybrid OpenCL s | Resident OpenCL s | CUDA s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048² × 39 | 1 | 84.74 | 31.73 | 15.94 | 2.64 |
| 2048² × 39 | 4 | 73.82 | 57.43 | 29.13 | 4.54 |
| 2304² × 39 | 1 | 112.05 | 42.25 | 20.01 | 3.54 |
| 2304² × 39 | 4 | 98.36 | 65.48 | 34.62 | 5.65 |

CPU: Phase 5 reference 80ab4b3. Hybrid: ed36c67. Resident: 2d8f8ac.
CUDA: build with the shared TSV fix before the OpenCL-only MSE change;
all four CUDA TIFFs matched Phase 5 exactly. Full-size hybrid runs preceded
the final device-limit and diagnostic changes. The CPU baseline and some
hybrid timings overlapped other work; do not infer speedups from these runs.

| Width / tiles | Hybrid relative L2 / max abs | Resident relative L2 / max abs | CUDA relative L2 / max abs |
| --- | --- | --- | --- |
| 2048 / 1 | 6.833e-7 / 0.10156 | 6.834e-7 / 0.10547 | 6.280e-7 / 0.08594 |
| 2048 / 4 | 5.085e-7 / 0.07422 | 4.372e-7 / 0.06250 | 8.022e-5 / 21.75879 |
| 2304 / 1 | 7.185e-7 / 0.12891 | 7.231e-7 / 0.12891 | 6.647e-7 / 0.09375 |
| 2304 / 4 | 5.341e-7 / 0.08594 | 5.238e-7 / 0.08203 | 7.762e-5 / 22.16699 |

The original shbcl crashed on Windows on the synthetic fixture. The original
shbcl2 failed both untiled plans with VkFFT error 4001. No exact baseline
exists for those failures. The weighted retry succeeded at 2205² × 117 and
2464² × 117. Original tiled shbcl2 runs took 32.62 and 41.52 s. Both final
tiled TIFFs matched those originals exactly, with one plan creation and three
reuses each. Both final untiled TIFFs matched the first repaired build.

## Regression scope

Each of the buffer, context, plan, engine, capability and selector steps
passed 16 Windows TIFF comparisons: seven per OpenCL implementation
(1–4 updates, BQ 0, tiled BQ 1, absolute early stop), CPU and CUDA controls.
Hybrid comparisons used the first repaired build. Additional checks covered
zero updates, TSV, numbered dumps, MSE, forced plan rebuilding and routing.

For the 65 × 52 × 13 fixture, automatic OpenCL latest(50) was byte-identical
to explicit shbcl2 previous(51). Relative L2 against CPU previous(51) was
5.590e-5 for hybrid, 4.285e-5 for resident and 4.234e-5 for CUDA.
Full-stack 50-update accuracy was not assessed in Phase 5B.

WSL CPU and CUDA builds passed 30 host TIFF comparisons and the CUDA
regression script. The WSL installation lacked an OpenCL ICD and headers;
OpenCL execution was tested on Windows only. AMD and Intel were not tested.
Use the checks in the README on each target device before deployment.
