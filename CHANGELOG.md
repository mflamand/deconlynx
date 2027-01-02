# DeconLynx changelog

## Unreleased

### Resident OpenCL

- Remember a successful weighted VkFFT fallback grid across runs to avoid
  repeating a failed allocation. Set `DW_CL_FFT_CACHE=off` to bypass it.

### SHB iteration output

- All SHB methods now save the last completed update. Use `--iter 50`
  for 50 updates on CPU, CUDA or OpenCL, including automatic fallback.
  Remove the former CUDA output flag from existing command lines.

### Adaptive CUDA real/complex work storage

- Share one real work volume with the complex FFT spectrum when useful.
  Fixed grids try compact storage before splitting. FFT tuning benchmarks
  both storage modes and caches the winning grid and mode together.
- Set `DW_CUDA_WORK_BUFFER` to `auto` (default), `shared` or `separate`.
  The v2 timing cache does not reuse pre-integration records.

### CUDA accuracy-first planning

- Reserve 7% of free VRAM and stop at the first fitting XY layout, starting
  untiled. Default to 192 pixels of padding per internal side for CUDA SHB.
- Reuse the globally cropped, normalized PSF on compatible tiles. Add
  `DW_CUDA_GLOBAL_INIT=1` for controlled comparisons with a whole-image
  flat start. Default initialization remains local to each tile.

### Tiled CUDA background

- Estimate one background per image using the untiled SHB minimum and
  offset rule. Explicit `--bg` still wins. For previous results, set
  `DW_DISABLE_CUDA_GLOBAL_BG=1` to restore per-tile estimates.

### GPU-resident tile assembly

- Blend CUDA SHB tiles directly from device iterates into an output volume
  using an XY weight map. Keep the existing disk path when the workspace
  and output cannot fit together or `DW_DISABLE_CUDA_ASSEMBLY=1` is set.
- Record GPU phase timings and host tile costs with `--cuda-profile`.

### Cropped CUDA output

- Download only the original image or tile extent after SHB iterations.
  Full diagnostic dumps and `DW_DISABLE_CUDA_CROP=1` retain the padded
  transfer and CPU crop. Both routes use the current estimate.

### CUDA SHB initialization

- Initialize both flat SHB estimates on the GPU from the original scalar
  image mean over the padded grid. This removes the padded estimate upload
  and device copy. Set `DW_DISABLE_CUDA_INIT=1` to restore the host path.

### CUDA PSF preparation

- On a spectrum cache miss, CUDA SHB uploads the compact PSF, finds its
  first maximum, pads and centers it on the GPU and reuses the forward
  cuFFT plan. Full diagnostic dumps and `DW_DISABLE_CUDA_PSF=1` retain
  the FFTW path. CPU and OpenCL preprocessing are unchanged.

### Linux and WSL2 executable

- Linux builds now produce `deconlynx` and a relative `dw` symlink.
  Both commands are installed together. Existing CMake scripts can
  continue to build the `dw` target.

### Command-line identity

- The main CLI banner and `--version` now identify DeconLynx and credit
  Deconwolf 0.4.7 as the upstream base. Log fields and TIFF metadata are unchanged.

### Native Windows executable

- Renamed the primary Windows executable to `deconlynx.exe`. Each link
  also writes an identical `dw-cuda.exe` for existing scripts. Keep both
  files together with the runtime DLLs when updating a deployment.

### Documentation

- Adopted DeconLynx as the name of the independent `cuda-wsl` fork.
  The initial documentation change did not require script migration.
- Added [credits](AUTHORS.md) and [citation guidance](README.md#citation-and-license).

### Earlier work on this branch

These changes predate the rename and are relative to
[upstream Deconwolf 76c7bbe](https://github.com/elgw/deconwolf/commit/76c7bbe1d0713a9ed330740dd2052afd3b84741d).

- Added CUDA/cuFFT SHB and automatic CUDA, OpenCL or CPU selection via
  `--gpu`.
- Added VRAM-aware tiling, shared cuFFT scratch space and reuse of plans,
  PSF spectra, boundary weights and device allocations across compatible tiles.
- Added optional joint FFT and tile tuning with persistent GPU-specific
  timings. Padding and tile changes can affect the reconstructed volume.
- Added WSL2 validation and native Windows build support, including an
  optional multi-architecture CUDA build, LLVM 23 setup and a pinned
  vcpkg registry baseline of `2026.10.16`.
