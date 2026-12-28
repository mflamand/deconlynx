# Deconwolf CUDA on WSL2

Experimental local branch cuda-wsl based on https://github.com/elgw/deconwolf/commit/76c7bbe.
Tested on Ubuntu 24.04, CUDA 13.1, GeForce RTX 3080 (10 GiB). No system install needed.

## Build from this repository in Ubuntu

Use CMake 3.18 or newer, GCC, FFTW3 (float/OpenMP and double), GSL, libpng, libtiff,
and the CUDA toolkit with cuFFT. Verify GPU visibility with nvidia-smi.
Architecture 86 is for this RTX 3080. Adjust it for other GPUs.

```bash
cmake -S . -B ~/dw-build-cuda -DENABLE_GPU=OFF -DENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build ~/dw-build-cuda -j8 --target dw
bash util/check_cuda.sh ~/dw-build-cuda/dw
~/dw-build-cuda/dw --method shbcuda --iter 20 --float --out result.tif image.tif psf.tif
```

ENABLE_GPU controls OpenCL. Prefer explicit --method shbcuda over --gpu, which
prefers OpenCL if both are built. Use --method shb for CPU. To select an NVIDIA
device, set CUDA_VISIBLE_DEVICES before starting dw.

## Numerical check

The optional second argument to check_cuda.sh is an independent upstream CPU binary.
On this machine: bash util/check_cuda.sh ~/dw-build-cuda/dw ~/dw-build-cpu/dw

12 requested iterations, float TIFF, 65 x 52 x 13 synthetic volume with an edge
feature and asymmetric 11 x 9 x 7 PSF. Short-PSF warnings are expected on this fixture.
Relative L2 error against unmodified upstream CPU SHB (acceptance: below 1e-4):

| Boundary quality | Relative L2 |
|---|---:|
| 0 | 1.1331375e-6 |
| 1 | 8.9909926e-7 |
| 2 | 1.3752146e-6 |

## Scope

CPU: TIFF I/O, PSF preparation, FFTW planning, boundary weights, initialization and
stopping logic. GPU: resident iterates, extrapolation, forward and adjoint 3D
cuFFT convolutions, ratio, error reduction and positivity. The final buffer swap
matches upstream CPU SHB, which returns the previous iterate. Specify multiple
iterations explicitly. This is not a port of the separate unaccelerated RL method.

Not validated on experimental stacks, tiled processing, very large volumes or
adaptive stopping. Device memory includes cuFFT workspaces in addition to image
buffers. No automatic fallback on CUDA allocation errors. No speedup claim.
