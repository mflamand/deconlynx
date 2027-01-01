# DeconLynx: CUDA builds and validation for WSL2 and Windows

[DeconLynx](README.md) is an independent fork based on
[this Deconwolf revision](https://github.com/elgw/deconwolf/commit/76c7bbe1d0713a9ed330740dd2052afd3b84741d).
Build the `cpp-core` branch for these tests. The native Windows build
produces `deconlynx.exe` and a compatibility copy named `dw-cuda.exe`.
Linux and WSL2 use `deconlynx` with `dw` as a relative symlink.
The CMake build target remains `dw` for compatibility, and `DW_*` settings
are unchanged.
See [project credits](AUTHORS.md) for the original method and fork contributions.

Tested on Ubuntu 24.04, CUDA 13.1, GeForce RTX 3080 (10 GiB). No system install needed.

## Build from this repository in Ubuntu

Use CMake 3.21 or newer, GCC (GNU C17), G++ (C++20),
FFTW3 (float/OpenMP and double), GSL, libpng, libtiff,
and the CUDA toolkit with cuFFT. Verify GPU visibility with nvidia-smi.
Architecture 86 is for this RTX 3080. Adjust it for other GPUs.
Host C++20 does not change the CUDA C++17 compiler mode. To choose a
specific host compiler pair, set `CC` and `CXX` before the first configure.

```bash
cmake -S . -B ~/dw-build-cuda -DENABLE_GPU=ON -DENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build ~/dw-build-cuda -j8 --target dw
bash util/check_cuda.sh ~/dw-build-cuda/deconlynx
~/dw-build-cuda/deconlynx --method shbcuda --iter 20 --float --out result.tif image.tif psf.tif
```

## CUDA buffer ownership on cpp-core

[`GpuBuffer<T>`](src/gpu_buffer.hpp) owns a single typed device allocation.
It is move-only, exposes element and byte counts, and reports CUDA status
without throwing. Allocate only on an empty owner; use `reset()` to release
early. Keep the allocating device current through destruction. The buffer
does not pool memory or implicitly grow an allocation.

The host tile owns the image, both estimates, optional separate real work,
FFT spectrum, error scalar and boundary-weight storage. Kernels receive a
non-owning view: swapping estimates or aliasing real and complex work does
not transfer ownership. Dense PSF storage belongs to the plan. Temporary
FFT sizing buffers are local to each trial.

[`CufftPlan`](src/cufft_plan.hpp) owns one cuFFT handle. A failed `make3d`
leaves an empty owner reusable. Tiles borrow handles via `get()`; they must
not destroy them. The forward and inverse plans execute serially and borrow
one `GpuBuffer<unsigned char>` sized to the larger workspace requirement.
Declare scratch before both plans so it is destroyed last. Concurrent FFTs
would need independent workspaces. Only the small GPU probe asks cuFFT to
allocate its own workspace.

[`GpuWorkspace`](src/shb_cuda.cu) owns the forward/inverse pair, shared
scratch and at most one tile. It binds both plans before committing a new
allocation, so a failed optimizer trial releases the partial pair. A GPU or
FFT shape change replaces the workspace. A tile shape or storage-mode change
only requires replacing the tile when the plan pair remains compatible.
Compressed PSF trials defer the image and first estimate until both measured
caches fit. Timing trials use the same scratch and alias rules, without
allocating a reconstruction tile.

[`GpuAssembly`](src/gpu_assembly.hpp) is independent of the FFT workspace.
One zeroed allocation holds the output followed by an XY normalization plane.
Kernels borrow only the pointers and strides. The accumulator survives tile
and grid changes. Finishing consumes the C handle and writes only the volume
in blocks of at most 16 MiB. Discarding an unfinished handle clears its slot
without writing partial output. An insufficient budget selects disk assembly
before the first tile is processed.

[`CompressedPsf`](src/psf_spectrum.cuh) is the tile's move-only owner of the
index and bitstream. The kernel sees a read-only view, valid until the owner
is reset or destroyed. Packing uses temporary buffers until the encode launch
succeeds. Budget rejection releases the temporary index and leaves the dense
input intact. The reported byte count includes the terminal index entry and
the final guard word. Moving a cache transfers both allocations without a
device copy. The owner must be destroyed on the allocating GPU.

Run the independent ownership tests from the repository root on a CUDA GPU:

```bash
nvcc -std=c++17 -arch=native util/check_gpu_buffer.cu -o /tmp/check_gpu_buffer
/tmp/check_gpu_buffer
compute-sanitizer --tool memcheck --leak-check full /tmp/check_gpu_buffer
nvcc -std=c++17 -arch=native util/check_cufft_plan.cu -lcufft -o /tmp/check_cufft_plan
/tmp/check_cufft_plan
compute-sanitizer --tool memcheck --leak-check full /tmp/check_cufft_plan
nvcc -std=c++17 -arch=native util/check_psf_spectrum.cu -o /tmp/check_psf
compute-sanitizer --tool memcheck --leak-check full /tmp/check_psf
# Replace build-cuda with the CMake CUDA build directory for this GPU.
nvcc -std=c++17 -arch=native util/check_gpu_assembly.cu build-cuda/libdw_cuda.a -lcufft -ldl -o /tmp/check_gpu_assembly
compute-sanitizer --tool memcheck --leak-check full /tmp/check_gpu_assembly
```

The buffer test resets its CUDA context. The plan test uses normal process
exit: on WSL with CUDA 13.1, forcing a device reset before exit reported a
6,967,984-byte allocation even in a direct cuFFT create/plan/destroy control.
The same control exited cleanly without a forced reset. Run `util/check_cuda.sh`
separately for reconstruction, tile reuse and storage-mode comparisons.

## Profiling CUDA runs

Add `--cuda-profile` to an existing CUDA command. It does not select a
backend or change the FFT optimizer. CPU and OpenCL skip profiling.
For example:

```bash
deconlynx --gpu --cuda-profile --cuda-fft-auto --cuda-latest --iter 50 --bq 2 --float --out result.tif image.tif psf.tif
```

In the output log, sum each `PROFILE host` phase in seconds across tiles.
Use `Took:` for the complete application processing interval, which also
includes uninstrumented work. The `PROFILE gpu` CUDA event times are **inside**
the host iterations interval. Forward and inverse each include both
convolutions per update; ratio_error includes clearing the error scalar.
PSF and weight FFTs are counted in setup, not iterative FFT times.
Profiling adds setup synchronization and event overhead; benchmark speed
with the flag off. `PROFILE memory` shows the tile's explicit device buffers
(including the PSF, excluding cuFFT workspace), plus device free and total
bytes sampled after setup. These are not peak VRAM measurements.

## Runtime selection

Run `deconlynx --gpu --iter 20 --float --out result.tif image.tif psf.tif` to try
CUDA first, then an OpenCL GPU, then CPU SHB. Without --gpu the default
remains CPU. The selected method appears in the output log. Selection happens
before processing, not after an allocation or kernel error during a run.

- ENABLE_GPU enables OpenCL discovery at build time. ENABLE_CUDA requires
  the CUDA toolkit. Set ENABLE_CUDA=OFF for an OpenCL/CPU-only build.
  Linux builds prefer static CUDA libraries when available; any dynamically
  linked libraries, including the OpenCL loader when linked, must be installed.
- Explicit --method shbcuda, shbcl2, shbcl or shb overrides --gpu in either
  order. An unavailable explicit GPU method fails rather than silently changing.
- --gpu --cldevice N skips CUDA and tries OpenCL device N (zero-based across
  platforms), falling back to CPU. CUDA_VISIBLE_DEVICES controls CUDA visibility.
- Set DW_DISABLE_CUDA=1 or DW_DISABLE_OPENCL=1 to skip that automatic probe.
  Unset these variables for normal operation. Explicit methods ignore them.
- In CUDA-enabled builds, --gpu --cuda-latest saves update N on all three
  paths. Without this flag, SHB retains its historical previous-update output.

## Native Windows build

For LLVM 23, the pinned vcpkg registry and the universal CUDA executable,
see the [Windows walkthrough](README.md#native-windows-build-with-llvm-23).
The example here uses the default output directory and a single GPU target.

Use a Visual Studio x64 C++ installation, the NVIDIA CUDA Toolkit, LLVM
with clang-cl and OpenMP, and vcpkg. The script uses an external tools
directory so dependencies and generated binaries stay out of source control.
Set DW_TOOLS to the directory containing llvm/bin/clang-cl.exe and
llvm/lib/libomp.lib. Set CUDA_PATH to the toolkit root. From PowerShell
in the repository root with vcpkg on PATH:

```powershell
vcpkg install --triplet x64-windows --x-manifest-root=windows --x-install-root="$env:DW_TOOLS\vcpkg_installed"
$env:DW_ARCH = "sm_86"  # Change for your GPU.
.\windows\build.cmd
$env:Path = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:Path"
.\build\native\bin\deconlynx.exe --version
```

The script defaults to the sibling native-win tools directory if DW_TOOLS
is unset. It links the CUDA runtime statically, copies cuFFT beside the executable
and delays loading cuFFT and OpenCL until needed. Without cuFFT, --gpu can
still use OpenCL or CPU. The WSL test script requires a Linux build.

### Comparing LLVM versions on Windows

To build with a second LLVM installation without changing the vcpkg baseline,
use absolute paths for the compiler root and a separate output directory.
The LLVM root must supply clang-cl, its resource headers, libomp.lib and
libomp.dll. Keep DW_TOOLS and the installed vcpkg packages unchanged.
For example, from the repository root in a fresh PowerShell session:

```powershell
$env:DW_LLVM_ROOT = (Resolve-Path ..\native-win\llvm23).Path
$env:DW_NATIVE_BUILD = "$PWD\build\native-llvm23"
$env:DW_ARCH = "sm_120"  # Change for your GPU.
.\windows\build.cmd
& "$env:DW_NATIVE_BUILD\bin\deconlynx.exe" --version
```

Without these overrides the build uses the original llvm directory and
build\native. Use a different output directory per compiler so each executable
loads its matching OpenMP runtime.

## Numerical check

The optional second argument to check_cuda.sh is an independent upstream CPU binary.
On this machine: bash util/check_cuda.sh ~/dw-build-cuda/deconlynx ~/dw-build-cpu/dw

12 requested iterations, float TIFF, 65 x 52 x 13 synthetic volume with an edge
feature and asymmetric 11 x 9 x 7 PSF. Short-PSF warnings are expected on this fixture.
Relative L2 error against unmodified upstream CPU SHB (acceptance: below 1e-4):

| Boundary quality | Relative L2 |
|---|---:|
| 0 | 1.1331375e-6 |
| 1 | 1.9971922e-6 |
| 2 | 3.5528244e-6 |

## Scope

CPU: TIFF I/O, PSF cropping and normalization, image sum and stopping logic.
GPU: flat SHB initialization, PSF padding, peak alignment and FFT, boundary weights, resident
iterates, extrapolation, forward and adjoint 3D
cuFFT convolutions, ratio, error reduction and positivity. The final buffer swap
matches upstream CPU SHB, which returns the previous iterate. Specify multiple
iterations explicitly. This is not a port of the separate unaccelerated RL method.

For positive boundary quality, CUDA fills the support mask in the existing work
buffer, applies adjoint convolution, normalizes, then takes the reciprocal only
above 0.01. Boundary quality 0 skips weights. CPU FFTW and cuFFT can round
differently; compare float volumes numerically rather than requiring bit equality.
Each run retains one forward/inverse cuFFT plan pair across consecutive tiles
on the same device with identical padded dimensions. A change of shape evicts
the pair before replanning. Inspect
the output log for 'cuFFT plans: created' and 'cuFFT plans: reused'.

## PSF spectrum cache

On a cache miss, CUDA temporarily stages the compact PSF in the destination
PSF spectrum allocation. The first maximum in X-fastest order defines the origin.
CUDA clears the real work buffer and scatters the samples into it, wrapping
the shift against the padded FFT dimensions. The existing forward cuFFT plan
writes directly to the cached spectrum before the scratch buffers are reused
for boundary weights or iteration. No additional full-volume allocation is
needed. The plan pair owns this read-only device spectrum. The
cache also keeps one copy of the cropped, normalized real PSF on the host.
Reuse requires the same device, padded dimensions, PSF dimensions and
byte-identical PSF samples. A different PSF replaces the spectrum; a new
plan shape or end of run releases it. No second device spectrum is needed.
Full diagnostic dumps bypass PSF and boundary weight reuse.

Look for `PSF transform: cuFFT` on misses. `PSF device setup` includes
the compact upload, padding, centering and completed transform. Hits skip
all four steps. For an FFTW control, set `DW_DISABLE_CUDA_PSF=1` or request
a full diagnostic dump. In that path, `PSF miss` reports host planning,
preparation and FFT separately from the device spectrum upload. CUDA still
performs the iterations. Keep the layout and FFT grid fixed when comparing
results because FFTW and cuFFT need not round identically.

Set `DW_DISABLE_PSF_CACHE=1` to repeat PSF preparation without disabling
cuFFT plan reuse. Unset both variables for normal operation.
The mixed-size regression test checks two hits and two misses, then forces
four misses and compares the resulting volumes.

## Flat SHB initialization

For the default flat start, the CPU still sums the input tile and divides
by the padded voxel count using the original rounding. A single CUDA kernel
fills both the current and previous estimates with that scalar, including
the padding. This also resets momentum on reused tiles. The GPU buffers
are the same size as before; the savings are in host allocations and copies.
Normal flat-start runs allocate only a compact host result. Iteration dumps
and TSV diagnostics still use a padded host buffer during processing.

Look for `SHB initialization: CUDA flat` in the log. Set
`DW_DISABLE_CUDA_INIT=1` to compare with host initialization and upload,
then unset it for normal use. The identity and low-pass starts always use
the host path. PSF preparation is controlled independently.

## Automatic background for tiled CUDA SHB

Without `--bg`, tiled CUDA SHB uses the same rule as untiled SHB:
`max(0.01, min(input) + offset)`. The minimum is measured across the
entire stack, not separately in each tile. The minimum scan uses a 4 MiB
host buffer and one sequential pass over the temporary float input.
The automatic estimate applies to both GPU and disk assembly. Look for
`CUDA global background:` once per image, or `PROFILE host global_background`
for scan time when profiling.

An explicit `--bg` is used as supplied, with no offset added or minimum
scan. Set `DW_DISABLE_CUDA_GLOBAL_BG=1` to recover the old per-tile
estimate for comparison. CPU and OpenCL behavior is unchanged. Changing
the background can change results; this does not eliminate differences
due to boundaries or padding.

## Shared PSF and experimental global flat start

CUDA SHB normalizes the full-image crop once and borrows that kernel
across tiles. Layout and assembly preflight use the same support. A small
BQ 0 or BQ 1 tile that cannot accommodate the kernel may still need a
local crop. The GPU spectrum cache still checks grid and kernel identity.

Set `DW_CUDA_GLOBAL_INIT=1` to compare the normal per-tile flat start
against the offset-adjusted image sum divided by the untuned, full-image
SHB work volume for the selected BQ. This opt-in experiment uses the
same sequential pass as automatic background estimation, or a separate
scan with explicit background. It does not change identity or low-pass
starts, untiled runs, CPU or OpenCL. The first extrapolation clamps the
seed to the background. Use `--cuda-profile` to see `PROFILE flat seed`
and `first_input`. Unset the variable to restore local starts.

## GPU-resident tile assembly

Tiled CUDA SHB tries to keep the output on the device. Before any tile is
processed it checks the largest selected tile workspace, including cuFFT
scratch, and keeps the normal 7% reserve. The accumulator and one XY
normalization plane require `4 * M * N * (P + 1)` additional bytes. This
check does not select a smaller FFT or change the number of tiles to make
the accumulator fit. For a 2304 x 2304 x 50 stack it adds 1,082,916,864 bytes.

The GPU reads the unpadded region of the chosen iterate, corrects positive
offsets and blends overlaps in the original tile order. No host result
tile is needed. The completed volume is downloaded in bounded chunks to the
existing raw output file for TIFF or NPY conversion. Input extraction is
unchanged. The log reports `CUDA tile assembly: resident` or `disk`.

When the extra space is unavailable, or for zero iterations, one-tile
debugging, full dumps and the padded readback control, the original disk
path remains available. Set `DW_DISABLE_CUDA_ASSEMBLY=1` to force it for
comparison. CPU and OpenCL do not use the accumulator.

With `--cuda-profile`, `target_init` includes assembly preflight, and
`assemble` measures each blend. Count `assembly_flush` once per image for
the final download and raw write. The accumulator is reported separately
from the per-tile memory counters. To compare with disk, include its
per-tile `readback` and `assemble` times, not just the blend time.

## Cropped CUDA output

For untiled runs or disk assembly, CUDA copies the original image or tile extent
from the low corner of the selected iterate directly into the output array.
The copy uses the padded row and slice strides on the GPU and compact
strides on the host. If X and Y are unpadded, a single contiguous copy
suffices. This does not change GPU allocations, tile overlap or blending.

The log reports `CUDA final readback: cropped` and the payload size in
bytes for each tile. Summing these sizes includes overlapping voxels.
Set `DW_DISABLE_CUDA_CROP=1` to download the padded result and crop on
the CPU for comparison. Unset it to restore direct output. `--fulldump`
always uses the padded route to preserve the full diagnostic image.

## Adaptive real/complex work buffer

The work spectrum and the real output of inverse transforms can share a
single allocation. This is separate from sharing the cuFFT plan workspace.
The estimate must survive for the multiplicative update, so the first
forward transform still reads a separate packed estimate. The inverse,
ratio, adjoint forward and final inverse can reuse the spectrum allocation.
The cached PSF, weights and both estimates remain full precision.

For a logical grid A x B x C the shared path saves 4*A*B*C bytes.
In-place real rows use 2*(floor(A/2)+1) floats, one extra for odd A and
two for even A. Only work accesses use that stride. Normalization, PSF
centering, iteration buffers and readback keep their logical dimensions.

- `DW_CUDA_WORK_BUFFER=auto` (default): prefer separate storage on a fixed
  grid, then try shared storage before rejecting the layout.
- `DW_CUDA_WORK_BUFFER=shared` or `separate`: restrict all shapes to that
  mode. Explicit tile sizes still require enough live VRAM.
- With `--cuda-fft-auto` and BQ 1 or 2, time each allowed, fitting
  combination using one warm-up and three repetitions of both FFT pairs.
  These trials omit the non-FFT kernels and disk I/O. The v2 cache stores
  the grid and mode together and ignores earlier timing records.

The `CUDA work buffer:` log reports bytes saved versus separate storage
on the same grid. Different tuned grids can change rounding or boundary
behavior. For a fixed-grid comparison, disable tuning and use the same
explicit tile size, BQ, background and iteration convention in both runs.

## GPU workspace and boundary weights

### Lossless PSF spectrum

For automatic layouts with BQ 1 or 2, the planner first tries the ordinary
FP32 spectrum. If the whole image would otherwise require tiling, it tries
shared work storage plus **both** packed caches. It computes the actual
normalized PSF transform and mask on each candidate grid, including index
and guard bytes in the same live VRAM budget. No host streaming is used
for this trial. If nothing fits, ordinary XY tiling remains available.

With `--cuda-fft-auto`, only measured fits are timed; among candidates
within 2% of the fastest FFT time, the lower-memory grid wins. The winning
plan is rebuilt and reserved before reading the input. Compressed choices
are not saved in the shape-only disk cache: a different PSF can have a
different encoded size. Without tuning the same check uses the fixed grid.
Setup can therefore take longer than a dense cache hit.

`DW_CUDA_PSF_SPECTRUM=auto` is the default. Use `dense` to disable trials
or `packed` to try them first, falling back to the ordinary planner if
incompatible. Explicit tile sizes, BQ 0, a host PSF, disabled tile/weight/PSF
caches, forced separate work or forced dense weights bypass compression.
The packed format stores groups of 128 real and imaginary components
separately, with eight-byte indexes. Multiplication decodes FP32 bits
directly; changing FFT grids can still change a reconstruction.

### Boundary weights

For BQ 1 and 2, `DW_CUDA_WEIGHTS=auto` tries dense FP32 grids first,
then lossless weights before increasing the tile count. Set it to
`dense` or `packed` to restrict the planner for comparisons. BQ 0
has no weights. Packed FFT timings have a separate disk cache key.

CUDA computes the same FP32 weights in the inverse FFT work area. Each
128-value group stores its minimum bit pattern, a word offset and exact
integer differences. The update kernel decodes those bits without FP16
conversion. The planner reserves 144 bytes per group plus eight bytes
per volume, including metadata and the final read guard. If the measured
stream exceeds this cap, the program keeps FP32 weights in host RAM and
uploads them in chunks on each update. This can be slower and requires
four host bytes per FFT voxel, but stays within the device weight budget.

`CUDA weights:` reports dense, packed or streamed and actual device bytes.
Compare results on identical FFT grids: the extra available memory may let
the optimizer select a different grid or eliminate tiling.

Each run keeps one tile workspace. Consecutive tiles reuse device allocations
when the device, padded dimensions, original tile dimensions, work buffer
mode and weight mode match. The current image is uploaded and both estimates
are reset for every tile. Scratch buffers
are overwritten before use. The read-only boundary weights are reused only
on a PSF cache hit with a matching workspace. Boundary quality 0 skips weights.
Incompatible allocations are released before replacement. The final workspace
is freed at run cleanup, not retained across images or processes.

The log reports Tile buffers: allocated/reused and weight cache: miss/hit/off.
Set DW_DISABLE_WEIGHT_CACHE=1 to recompute weights while reusing buffers.
Set DW_DISABLE_TILE_CACHE=1 to replace tile buffers and rebuild weights on
each tile while keeping compatible plans, scratch and PSF caching. Unset
both for normal operation. The regression suite compares the allocation and
plan-reuse logs with this switch on and off for BQ 0 and 2.

## Automatic VRAM selection

Omit --tilesize for automatic planning. The planner queries cudaMemGetInfo and,
when available on Linux/WSL, NVML for the same GPU UUID, takes the lower free
memory reading and reserves 7%. It checks the whole volume first, then
balanced XY divisions, including edge halos, PSF support, SHB buffers
and shared cuFFT scratch. It stops at the first fitting layout, even if
more tiles could use faster FFTs. This is a free-memory snapshot, not a
reservation against other applications. --tilesize N overrides selection;
--tilesize 0 forces the full volume. CUDA SHB defaults to 192 pixels of
padding per internal tile side. --tilepad N overrides this. Untiled jobs
have zero tile padding regardless of BQ or FFT tuning.

Use --cuda-latest to save update N after --iter N. Without it the upstream
SHB convention returns N-1. To validate N updates against the original CPU
binary, request N+1 there. Example:

```bash
~/dw-build-cuda/deconlynx --method shbcuda --cuda-latest --iter 50 --float \
  --threads 10 --noplan --bq 1 --tilepad 32 --out result50.tif image.tif psf.tif
```

The memory check is a snapshot, not a reservation. Other processes can still
consume memory after planning. No mid-run retry on allocation failure. If the
full image exceeds the budget and the options require an untiled job, it stops
instead of silently skipping preprocessing. Adaptive stopping is not validated.
Tiling changes local background estimates and blending, so compare iteration
counts using identical layouts. Run util/check_cuda.sh with bash to test all
border modes, latest-update selection and forced full-volume operation.
