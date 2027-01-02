# DeconLynx

DeconLynx deconvolves 3D widefield fluorescence microscopy images. It is
an independent fork of [Deconwolf](https://github.com/elgw/deconwolf)[^1],
not an official Deconwolf release. It retains the original Scaled Heavy
Ball (SHB) algorithm, CPU and OpenCL implementations, and PSF tools.

The `cpp-core` branch builds on the CUDA/cuFFT SHB backend from `cuda-wsl`.
With `--gpu`, DeconLynx selects CUDA, OpenCL or CPU before processing.
On CUDA, it sizes tiles using available GPU memory. The optional
[`--cuda-fft-auto` planner](#experimental-cuda-fft-tuning) compares FFT
dimensions and separate versus shared work buffers. CUDA can also use
[lossless PSF and weight compression](#lossless-cuda-psf-and-weight-compression)
to keep larger stacks untiled. Different padding or tiles can change the
reconstruction, so leave tuning off when comparing against the original grid.

## Quick start

Build from this branch for [Windows](#native-windows-build-with-llvm-23)
or [Linux/WSL2](CUDA-WSL.md#build-from-this-repository-in-ubuntu).
Upstream installers do not include the DeconLynx changes.

With the Linux executable on PATH, supply a TIFF stack and its point
spread function (PSF). This example requests 50 updates and float output:

```bash
deconlynx --gpu --iter 50 --float --out result.tif image.tif psf.tif
```

On Linux and WSL2, `dw` is a relative symlink to `deconlynx`. Keep both
files together if you move the executable and need the legacy command.

On Windows, run the same options with `.\deconlynx.exe` from the build's
`bin` directory. Existing scripts can keep using `.\dw-cuda.exe`: the
Windows build creates a byte-identical compatibility copy alongside the
primary executable. Both names use the same `DW_*` variables and cache
paths. Both names print `DeconLynx (based on Deconwolf 0.4.7)` with
`--version`. The number identifies the upstream base, not a DeconLynx release.

See the [build and validation guide](CUDA-WSL.md), [change history](CHANGELOG.md)
and [project credits](AUTHORS.md).

## Mixed C17 and C++20 builds

The main executable now requires a **C++20 host compiler** alongside a
GNU C17 compiler, including for CPU-only builds. Use CMake 3.21 or newer
for the top-level build. CUDA remains optional in CMake and uses its own
C++17 mode. The native Windows script uses Clang for C and C++ and nvcc
for CUDA. Start with a fresh build directory when changing branches.

The C command-line interface calls a small C++ module through
[`cli_identity.h`](src/cli_identity.h). Run `deconlynx --version` to check
that the mixed-language executable links and reports the existing upstream
attribution. The numerical backends have not been ported to C++20.

## Reconstruction engine

### Phase 6 architecture

The CLI and in-memory clients link the same static `dw_engine` library.
The C++20 [reconstruction pipeline](src/pipeline.cpp) runs the selected
backend once for a whole volume or once per tile.

```mermaid
flowchart TD
    CLI["DeconLynx CLI"] -->|Files| Pipeline
    Client["In-memory client"] -->|dl_reconstruct| Pipeline
    subgraph Engine["dw_engine"]
        Pipeline["ReconstructionPipeline"] --> Source["ImageSource"]
        Source --> PSF["PsfModel"]
        PSF --> Layout{"Reconstruction layout"}
        Layout -->|Whole volume| Backend
        Layout -->|Tiled CLI job| Scheduler["TileScheduler"]
        Scheduler -->|One tile at a time| Backend
        Backend["SHB backend: CPU / FFTW, OpenCL / VkFFT, or CUDA / cuFFT"]
        Backend -->|Whole result| Writer["OutputWriter"]
        Backend -->|Tile results| Assembler["TileAssembler"]
        Assembler -->|Assembled volume| Writer
    end
    Writer -->|CLI| File["TIFF or NPY"]
    Writer -->|Untiled client| Buffer["Float buffer"]
```

Untiled kernels take ownership of the prepared PSF and send their result
directly to `OutputWriter`. Tiled jobs retain the global PSF until
`TileAssembler` finishes combining the tiles on the host or CUDA device.

### In-memory API

For an in-process client, include [deconlynx.h](src/deconlynx.h) and link
`dw_engine`. [check_engine.c](util/check_engine.c) is a standalone example.
Pass packed, X-fastest float image and PSF buffers, fixed iteration count
and CPU (0) or automatic GPU selection (1). Inputs are copied; release the
returned image with `dl_free`. This first API is untiled, BQ2, with CLI
defaults including the intensity offset (+5 on the zero-update path).
Use the CLI for file I/O, manual tiling or explicit backend selection.

Run one job at a time. Some legacy allocation, FFT and device failures
still terminate the process. Use a worker process for crash isolation.
Build with `cmake --build build --target dw_engine_test` and run
`build/dw_engine_test`. On Windows, after a full build, run
`windows\build.cmd c test` with the same build environment.

## CUDA resource ownership

On `cpp-core`, the CUDA backend uses C++17 RAII (Resource Acquisition Is
Initialization). Each device allocation or cuFFT handle has one host-side
owner that releases it on destruction. The [C interface](src/shb_cuda.h)
uses opaque handles. Kernels receive non-owning views, not the C++ owners.
CPU and OpenCL runs bypass these classes.

| Owner | Resource and lifetime |
| --- | --- |
| [`GpuBuffer<T>`](src/gpu_buffer.hpp) | Owns one typed device allocation. Moving transfers ownership without copying device data. `data()` borrows the pointer; `reset()` releases it early. |
| [`CufftPlan`](src/cufft_plan.hpp) | Owns one move-only cuFFT handle. Reconstruction plans borrow scratch from the workspace. Callers of `get()` must not destroy the handle. |
| [`GpuWorkspace`](src/shb_cuda.cu) | Owns the forward and inverse plans, one shared scratch allocation and at most one `GpuTile`. The tile owns the image, both SHB estimates, work buffers, boundary weights and error scalar. |
| [`GpuAssembly`](src/gpu_assembly.hpp) | Owns the output volume and one XY plane of blending weights in a single allocation. It survives workspace changes until the image is written or discarded. If it cannot fit, assembly falls back to disk before the first tile. |
| [`CompressedPsf`](src/psf_spectrum.cuh) | Owns the tile's lossless PSF index and bitstream as a move-only pair. A rejected packing trial frees temporary storage and leaves the dense input intact. Kernels borrow a read-only view. |

### Reuse and cleanup

- **FFT plans and scratch:** A matching GPU and padded FFT grid allow reuse.
  The transforms run serially, so scratch is sized to the larger requirement,
  not their sum. Both plans must be destroyed before scratch is released.
- **Tile buffers:** Reuse also requires matching unpadded dimensions, work
  layout and weight format. Swapping estimate pointers or
  [sharing real and complex work storage](#adaptive-cuda-work-buffer) does
  not transfer ownership. This aliasing is separate from cuFFT scratch sharing.
- **PSF and weights:** The dense PSF belongs to `dw_gpu_plans`, alongside
  the workspace. The compressed alternative belongs to the tile. Reusing
  boundary weights requires a matching PSF as well as compatible buffers.

Keep the allocating GPU current during cleanup. See the
[ownership tests and Compute Sanitizer commands](CUDA-WSL.md#cuda-buffer-ownership-on-cpp-core)
and the [CUDA regression suite](util/check_cuda.sh) for validation.

## Volume shapes and borrowed views

[`VolumeShape` and `VolumeView<T>`](src/volume.hpp) share the same X-fastest
layout in host C++20 and CUDA C++17. Neither type owns memory. A shape
describes logical dimensions, while a view also records where each row and
slice starts in the backing allocation.

```cpp
using namespace deconlynx;
float storage[8 * 6 * 4]{};
auto full = VolumeView<float>::contiguous(storage, {8, 6, 4}, 192);
auto roi = full.subview(1, 2, 0, {4, 3, 2});
if (roi) roi(0, 0, 1) = 1.0f;  // storage[65], not a packed 4 x 3 slice
```

- Use `VolumeShape::from(x,y,z)` before narrowing external dimensions.
  Invalid or overflowing counts return zero. `fits_int()` separately checks
  the signed index limit used by the SHB kernels.
- Pass capacity and strides in **elements**, not bytes. View factories return
  an empty view on invalid bounds. Check the view before indexing: per-voxel
  access is unchecked. Use `as_const()` for read-only access.
- A crop retains its parent's strides and never copies voxels. The backing
  allocation must remain alive and accessible on the calling CPU or GPU.
  CUDA tile blending and cropped readback use the same low-corner view of
  the current SHB estimate, rebuilt after pointer swaps.

Run the [volume tests](util/check_volume.cpp) from the repository root:

```bash
c++ -std=c++20 util/check_volume.cpp -o /tmp/check_volume && /tmp/check_volume
nvcc -std=c++17 -arch=native -x cu util/check_volume.cpp -o /tmp/check_volume_cuda
compute-sanitizer --tool memcheck --leak-check full /tmp/check_volume_cuda
```

### CPU image ownership

[`HostVolume<T>`](src/host_volume.hpp) owns a contiguous CPU image and
returns a borrowed `VolumeView<T>` through `view()`. Moving the owner moves
the pointer and shape, not the voxels. The allocator is the same 64-byte
aligned `fim_malloc` / `fim_free` pair used by the C image routines.

- `allocate(shape)` rejects empty or overflowing shapes and occupied owners.
  Actual allocation failure follows the existing fatal FIM error policy.
- `take_fim(pointer, shape)` accepts only a uniquely owned, full FIM
  allocation. It clears the source pointer on success. Never pass a crop,
  a borrowed input, or memory from `new[]`, `fftwf_malloc` or CUDA.
- `reset()` frees storage early. `release()` transfers responsibility to
  the caller, for example when an FFT consumes or reallocates its input.

The [SHB host bridge](src/shb_host.cpp) keeps the `deconvolve_shb` C entry
point. Each call owns the current and previous estimates, CPU boundary
weights and a temporary image. The [C iteration loop](src/method_shb.c)
borrows pointers and swaps the owners' roles after each CPU update. The
result passes back to C for `fim_free`; a GPU-resident tile returns no host
image. FFT spectra and the caller's input are not owned by these slots.

On Linux/WSL with the build dependencies installed, compare two latest-only builds on
synthetic stacks and test the allocator independently from the repository root:

```bash
bash util/check_host_shb.sh /path/to/cpu/deconlynx /path/to/cuda/deconlynx
bash util/check_shb_updates.sh /path/to/cuda/deconlynx shb shbcuda
cc -std=gnu17 -O1 -DNDEBUG -DUNIX -fopenmp -ffunction-sections -fdata-sections \
  -fsanitize=address,undefined -Isrc/kdtree/include -Isrc/trafo/src \
  -c src/fim.c -o /tmp/deconlynx-fim-test.o
c++ -std=c++20 -O1 -fsanitize=address,undefined util/check_host_volume.cpp \
  /tmp/deconlynx-fim-test.o -Wl,--gc-sections -lfftw3f -fopenmp -o /tmp/check_host
/tmp/check_host
```

### GPU image ownership

[`GpuVolume<T>`](src/gpu_volume.hpp) combines a move-only `GpuBuffer<T>`
with a checked `VolumeShape`. Its `view()` borrows device memory without
copying it. Pass the view to a kernel, not the owner. A const owner returns
a read-only view. Keep the allocating GPU current until cleanup.

- `allocate(shape)` rejects empty or overflowing shapes and occupied owners.
  Moving transfers the shape and device pointer together. `reset()` empties
  the volume. Neither operation copies voxels.
- `upload(host.view().as_const())` and `download(host.view())` return CUDA
  status codes. Host and device dimensions must match exactly. Padded host
  views transfer only their logical voxels, leaving gaps untouched.
- SHB stores the input at its original dimensions, both estimates at the
  padded dimensions and the R2C spectrum at `(X/2 + 1, Y, Z)` using integer
  division. In shared mode the real work pointer borrows spectrum storage.
  Scratch, packed streams and variable-sized weight buffers are not volumes.

Run the [GPU volume test](util/check_gpu_volume.cu) on a CUDA GPU:

```bash
nvcc -std=c++17 -arch=native util/check_gpu_volume.cu -o /tmp/check_gpu_volume
compute-sanitizer --tool memcheck --leak-check full /tmp/check_gpu_volume
```

### CUDA FFT layout

[`FftLayout`](src/fft_layout.hpp) describes the input and padded real grid
without owning storage. The planner and workspace use the same X-fastest
spectrum shape, `(floor(X/2)+1, Y, Z)`. When real work borrows the spectrum,
each row has one extra float for odd X or two for even X. The input and
estimates stay packed.

`buffer_bytes` counts the input, two estimates, optional separate real work,
optional dense weights, two complex spectra and the error scalar. This is
not peak VRAM: the planner adds shared cuFFT scratch and substitutes packed
weights or a compressed PSF where applicable. Invalid grids return `SIZE_MAX`.

Check the layout rules without a GPU:
`c++ -std=c++17 -fsyntax-only util/check_fft_layout.cpp`.

### GPU memory plan

The planner reserves 7% of free VRAM, rounded down to whole bytes. A
later free-memory sample can tighten the job cap, but the reserve is not
applied again to an already capped budget. Estimates are not reservations:
an allocation can still fail if another program takes memory.

- **Workspace:** fixed grids prefer a separate padded FP32 work volume
  when it fits. Shared mode reuses the working spectrum. The FFT tuner
  can time both modes unless an explicit work policy restricts it.
- **cuFFT scratch:** forward and inverse plans execute serially. Both
  preflight and allocation use the larger scratch request, not their sum.
- **Assembly:** tiles run one at a time. The resident output needs one
  FP32 stack plus one XY normalization plane. The `CUDA global plan` log
  adds these bytes to the largest tile, including scratch. The earlier
  `CUDA auto` peak describes only that tile. If the combined allocation
  cannot fit, disk assembly preserves the original tile budget.

#### PSF and boundary weights

[`GpuMemoryPlan`](src/gpu_memory_plan.hpp) uses the FFT layout to count
one tile's resident buffers. The working spectrum always stays dense.
Only the cached PSF changes representation. The plan counts shared cuFFT
scratch once. `GpuMemoryPlan::Weights` accounts for the padded real grid
independently of PSF representation.

- Dense: base + one dense PSF spectrum + weights.
- Compressed: base + measured PSF index and payload (including the guard
  word) + weights. The encoder must leave room for minimum weight metadata
  and save at least one byte. The final fit uses actual weight bytes.

The `CUDA PSF accounting` log reports the dense and packed PSF sizes,
savings, and base **including** scratch. Add packed PSF and weight bytes
to that base to reproduce the selection total. Tile assembly and the VRAM
reserve remain outside this per-tile calculation.

Boundary-weight storage depends on the selected mode:

- BQ 0 needs no weights. Dense weights use one FP32 value per padded voxel.
- Packed weights use 128-voxel groups, including the final partial group.
  Each group needs a minimum and an offset. Add a terminal offset, one
  guard word and the measured payload. The ordinary reservation is 144
  bytes per group plus 8 bytes, including metadata.
- If ordinary packing exceeds that reservation, exact FP32 weights stay
  on the host and only the bounded staging buffer counts against VRAM.
  A compressed-PSF trial instead uses the actual remaining budget and
  rejects an oversized stream rather than falling back to host staging.

`CUDA weight accounting` compares dense bytes and the ordinary reservation
with the allocated device bytes. Metadata is included in the device total.
Check the budget boundaries without CUDA:
`c++ -std=c++17 -fsyntax-only util/check_gpu_memory_plan.cpp`.

### CUDA execution planning

The [C++ execution planner](src/execution_plan.hpp) keeps decisions separate
from the owners of CUDA allocations. The C SHB loop receives the validated
FFT dimensions and storage flags before allocating its padded images.

- `FftCandidate` keeps a grid, workspace choice, byte count, timing and
  persistent cache slot together.
- `FftPlanner` generates and ranks legal grids. It preserves the circular
  grid for BQ 0 and the axial period for BQ 1. The compressed PSF search
  prefers the smaller footprint within 2% of the fastest timing.
- `FftPlanCache` holds up to 128 process-local choices and uses the existing
  disk records. Disk hits reconstruct the candidate and recheck cuFFT
  workspace. Neither cache stores image pixels or GPU handles.
- `TilePlan` counts the runtime cost of repeated tile shapes while budgeting
  only the largest tile. The first feasible division wins.
- `ExecutionPlan` validates each actual tile against its boundary mode,
  budget, FFT grid and output strategy. The `CUDA execution` log distinguishes
  direct, resident and disk output. Packed weights describe the requested
  policy; the later `CUDA weights` line reports the actual storage.

### SHB execution and estimate selection

The C entry point creates one [DeconvolutionSession](src/shb_host.cpp)
per image or tile. It owns the host image slots, iteration loop and selected
CUDA plan description. The outer run retains the reusable GPU workspace,
PSF cache and assembly so a resident result remains valid until consumed.

- `ShbParameters` captures the resolved background, momentum limit, metric,
  positivity and stopping criteria. `ShbState` tracks completed updates and
  host estimate roles without copying voxels.
- `CpuShbEngine` adopts each new FFT result after the [C kernels](src/method_shb.c)
  finish reading the previous estimate. `CudaShbEngine` borrows the GPU
  workspace and selects resident, cropped or full readback.
- `IterationMonitor` uses the existing convergence rules and owns per-tile
  profiling. Iteration dumps sample before the update; TSV samples after it.

SHB always returns the last completed update. With `--iter 50`, all backends
return update 50, including automatic fallback and individual tiles. See the
[iteration output convention](ITERATION_OUTPUT.md) for validation details.

### OpenCL execution

Both OpenCL paths use the same C++ session loop, momentum schedule,
convergence monitor and diagnostic ordering as the CPU and CUDA engines.
The [OpenCL adapter](src/opencl_iteration.h) preserves backend-specific
numerics, including the historical uncapped OpenCL momentum and background
defaults. The C kernels remain distinct:

- `--method shbcl` keeps the estimates on the host and offloads FFT work.
- `--method shbcl2` keeps the estimates on the device. The default
  I-divergence reduction runs there. Requesting MSE downloads the prediction
  and observation for the host calculation. Dumps and TSV also cost transfers.
- `--gpu` probes CUDA, then an available OpenCL GPU with a working compiler
  and queue, then CPU. `--cldevice n` bypasses CUDA in automatic mode.
  Explicit methods do not silently change backend after a failure.

[OpenClContext](src/opencl_host.cpp) owns the queue, kernel/program pairs,
typed buffer pool and initialized VkFFT application. Each run retains at
most one live OpenCL environment. Reuse requires the same device, input
shape and work shape; `DW_DISABLE_CL_REUSE=1` forces rebuilding for comparison.
The device's maximum allocation is a per-buffer bound, not available VRAM.
If weighted shbcl2 planning fails to allocate, one retry uses smooth FFT
sizes. After a successful reconstruction, subsequent processes try that
grid first. Look for `VkFFT grid cache: saved` and `VkFFT grid cache: hit`.
The cache never changes a circular grid (BQ 0) or hybrid OpenCL. It does
not implement CUDA's automatic memory or tile optimizer for OpenCL.

The preference is separate from the VkFFT kernel binary. It is scoped to
the device index, model, memory limits, driver, OpenCL and VkFFT versions,
boundary quality, input shape and FFT grids. A malformed record is ignored.
If the preferred plan cannot allocate, it is discarded and the original
grid is tried. The cache contains no image data or input filenames.

Set `DW_CL_FFT_CACHE` to a directory or `off` to bypass lookup and storage.
The default is `%LOCALAPPDATA%\Deconwolf\vkfft-grid` on Windows and
`$XDG_CACHE_HOME/deconwolf/vkfft-grid` (or `~/.cache/deconwolf/vkfft-grid`)
on Linux. On a machine with a known weighted-grid retry, test separate
processes using `util/check_vkfft_grid.ps1 -Exe PATH -Image STACK -Psf PSF`.

With an OpenCL GPU and libtiff development headers, run
`bash util/check_opencl.sh /path/to/deconlynx` in a native POSIX build.
For full-volume comparison, compile `util/compare_shb.c` with libtiff and
libm. Pass the reference first. It rejects dimension and nonfinite-value
errors and reports relative L2 and maximum absolute voxel difference.
See [Phase 5B validation](PHASE5B.md) for the measured grids, timing
limitations and numerical results.

Run the host policy tests without CUDA:

```bash
c++ -std=c++17 util/check_execution_plan.cpp -o /tmp/check_execution_plan
/tmp/check_execution_plan
```

For numerical regression, keep FFT grids fixed and compare each tile layout
with its own reference. Untiled and tiled runs need not match one another.

## Native Windows build with LLVM 23

The tested Windows x64 build uses LLVM 23.1.7. The
[Windows manifest](windows/vcpkg.json) pins the vcpkg **registry baseline**
to `2026.10.16` (`9eec002df1cd109f8f104cd966a763daf9751489`), not the
version of `vcpkg.exe`. This resolves libpng 1.6.59, FFTW 3.3.11 with
threads, GSL 2.8 and libtiff 4.7.2. For WSL2, follow the
[Ubuntu build instructions](CUDA-WSL.md#build-from-this-repository-in-ubuntu) instead.

Install Visual Studio with the x64 C++ tools and Windows SDK, the NVIDIA
CUDA Toolkit with cuFFT, and Git-based vcpkg with `vcpkg` on PATH.
Check that `CUDA_PATH` points to the toolkit root. Use an LLVM 23
installation with Clang resource headers, `bin\clang-cl.exe`,
`lib\libomp.lib` and `bin\libomp.dll`.

Run these commands in PowerShell from the repository root. Adjust the
LLVM path and GPU architecture for your system. Separate dependency and
output directories keep earlier builds intact.

```powershell
$parent = Split-Path -Parent $PWD.Path
$env:DW_LLVM_ROOT = Join-Path $parent 'native-win\llvm23'
$env:DW_TOOLS = Join-Path $parent 'tools-20261016'
$env:DW_NATIVE_BUILD = Join-Path $PWD.Path 'build\native-llvm23-vcpkg20261016'
$env:DW_ARCH = 'sm_120'  # RTX PRO 4000 Blackwell; use sm_86 for RTX 3080.

& "$env:DW_LLVM_ROOT\bin\clang-cl.exe" --version
vcpkg install --triplet x64-windows --x-manifest-root=windows --x-install-root="$env:DW_TOOLS\vcpkg_installed"
if ($LASTEXITCODE) { throw 'vcpkg install failed' }
.\windows\build.cmd
if ($LASTEXITCODE) { throw 'Native build failed' }
& "$env:DW_NATIVE_BUILD\bin\deconlynx.exe" --version
```

### One Windows executable for multiple NVIDIA GPUs

With the same LLVM and vcpkg setup, use the following settings instead
of a single GPU target. Run a full build so the CUDA object is regenerated.

```powershell
$env:DW_ARCH = 'universal'
$env:DW_NATIVE_BUILD = Join-Path $PWD.Path 'build\native-universal'
.\windows\build.cmd
if ($LASTEXITCODE) { throw 'Universal build failed' }
& "$env:DW_NATIVE_BUILD\bin\deconlynx.exe" --version
```

This preset targets CUDA Toolkit 13.5. It embeds native kernels for
`sm_75`, `sm_80`, `sm_86`, `sm_87`, `sm_88`, `sm_89` (RTX 2000 Ada),
`sm_90`, `sm_100`, `sm_103`, `sm_107`, `sm_110` and `sm_120`, plus
`compute_120` PTX for compatible newer GPUs. Older toolkits may not
recognize every target. For a faster local build, set a single target
such as `sm_89` instead.

Copy the entire `bin` directory, not just `deconlynx.exe`. The destination
needs a compatible NVIDIA driver for CUDA and the x64 Visual C++ runtime.
Use `--method shbcuda` to test CUDA without automatic fallback. The
Windows executable is not a Linux or WSL build.

## Automatic GPU selection

Use `--gpu` to let DeconLynx choose a backend for SHB deconvolution.
Without `--gpu` or an explicit method, DeconLynx runs on the CPU.

```bash
deconlynx --gpu --iter 20 --float --out result.tif image.tif psf.tif
```

In the PowerShell session above, replace `deconlynx` with
`& "$env:DW_NATIVE_BUILD\bin\deconlynx.exe"`. With the default Windows
build directory, use `.\build\native\bin\deconlynx.exe` from the repository
root. Replace `image.tif` and `psf.tif` with
your image stack and point spread function.

DeconLynx tries the backends included in your build in this order:

| Priority | Backend | When selected |
| --- | --- | --- |
| 1 | CUDA (`shbcuda`) | An NVIDIA GPU can run the compiled kernels and create a cuFFT plan. |
| 2 | OpenCL (`shbcl2`) | CUDA is unavailable and an OpenCL GPU has a working driver, compiler and command queue. |
| 3 | CPU (`shb`) | Neither GPU backend is usable. |

**No NVIDIA GPU?** Use the same command. A compatible AMD or Intel GPU
can use OpenCL. To build without the CUDA toolkit, configure CMake with
`-DENABLE_GPU=ON -DENABLE_CUDA=OFF` and install the OpenCL development
headers and loader. If CMake cannot find OpenCL, that build will use the CPU.

Check the terminal for `Auto backend:` or the output log for `method:`.
Fallback happens **before processing starts**. A GPU error during a run,
such as running out of memory, does not restart the job on the CPU.

## Choose a specific backend

Replace `--gpu` in the example with one of these options:

| Option | Behavior |
| --- | --- |
| `--gpu --cldevice 0` | Skip CUDA and try OpenCL device 0, then fall back to CPU. Device numbering starts at 0 across platforms. |
| `--method shbcuda` | Require CUDA. |
| `--method shbcl2` | Require OpenCL for GPU-accelerated SHB. |
| `--method shbcl` | Require OpenCL for FFT acceleration. |
| `--method shb` | Run SHB on the CPU. |

An explicit `--method` overrides `--gpu` regardless of argument order.
If the requested GPU method is unavailable, Deconwolf reports an error
instead of switching backends. See [runtime selection](CUDA-WSL.md#runtime-selection)
for diagnostic switches and the SHB iteration convention.

### Experimental CUDA FFT tuning

Add `--cuda-fft-auto` to a CUDA-enabled build, for example:

```sh
deconlynx --gpu --cuda-fft-auto --iter 50 --float --noplan --bq 1 --out tuned.tif image.tif psf.tif
```

Without an explicit `--tilesize`, CUDA SHB tries the **whole image first**
and stops at the first balanced XY layout that fits. A square image uses
one, then four, then nine tiles as needed. A faster predicted FFT for nine
tiles cannot displace a fitting four-tile layout. This prioritizes fewer
seams over predicted FFT throughput. A single volume has no tile overlap;
boundary extension and optional FFT tuning still apply.

Split images use **192 pixels per side** at internal XY boundaries by
default. Override with `--tilepad N`, including zero. CUDA tiles reuse
the normalized, globally cropped PSF when the transform can represent it.
With `--cuda-fft-auto`, each distinct shape is tested on the original grid
and nearby VRAM-safe grids in both feasible storage modes. The logged FFT
cost includes repeated shapes.

### Adaptive CUDA work buffer

CUDA SHB can share the temporary real volume with its complex Fourier
spectrum, saving one FP32 volume without changing the logical FFT size.
Without FFT tuning, it prefers separate storage when it fits and tries
shared storage before splitting the image. With `--cuda-fft-auto`, it
compares measured grid and storage combinations for each shape
in the first fitting layout. Smaller memory usage is not always faster.

The default is `DW_CUDA_WORK_BUFFER=auto`. Set it to `shared` or
`separate` to restrict the planner for comparisons. Look for
`CUDA work buffer:` in the output log. For an isolated comparison,
keep the same tile layout and omit `--cuda-fft-auto`. Neither option
changes CPU or OpenCL storage. See [CUDA memory details](CUDA-WSL.md#adaptive-realcomplex-work-buffer).

CUDA SHB uses the GPU for PSF padding, centering and the forward cuFFT
even without `--cuda-fft-auto`. To compare with the earlier CPU FFTW
preparation, set `DW_DISABLE_CUDA_PSF=1`. See the
[PSF cache and validation notes](CUDA-WSL.md#psf-spectrum-cache).

Use `--tilesize 0` to force untiled execution or a positive size to fix
the layout and tune only its FFT grids. As before, explicit layouts bypass
automatic tile sizing. BQ 1 keeps the original Z length; BQ 2 may pad all
three dimensions. Extra volume is capped at 20% per grid. The forward
and inverse cuFFT plans run serially and
share one workspace sized for the larger requirement, both in trials and
in reconstruction. Automatic sizing counts this buffer once and reserves
7% of free VRAM. Look for `CUDA joint trial:` for the fitting layout and
`CUDA auto:` for the final choice. The log lists trial times, dimensions,
estimated peak memory and cache hits. The fastest FFT pair need not give
the fastest whole job, especially for short runs.

### Lossless CUDA PSF and weight compression

With automatic tile sizing and `--bq 1` or `--bq 2`, CUDA first tries
ordinary FP32 storage, then packs the boundary weights if needed. If the
whole stack still does not fit, it tries packing **both the PSF spectrum
and the boundary weights** with a shared work buffer before splitting XY.
The GPU decodes the original FP32 bits directly during multiplication and
the SHB update. There is no FP16 conversion. Compression itself is lossless;
choosing a different FFT grid or tile layout can still change the result.

For the combined trial, the planner measures both caches on each candidate
grid and includes their indexes, work buffers and cuFFT workspace in one
budget, leaving 7% of free VRAM in reserve. With `--cuda-fft-auto`, it
times only grids that fit and chooses the lowest-memory grid within 2% of
the fastest FFT pair. Without tuning, it checks only the original grid.
If no whole-volume grid fits, automatic tiling remains available.

#### 92-plane Cy3 benchmark

On an NVIDIA RTX PRO 4000 Blackwell (24 GB) running native Windows, CUDA
completed **50 updates of a 2304 × 2304 × 92 stack untiled in 34.61 s**.
This capacity test extended a 50-plane Cy3 stack by reflecting Z planes.
The 93-plane test switched to four tiles with 192-pixel padding. Available
VRAM, PSF and FFT dimensions affect the cutoff; 92 is not a fixed limit.

Run the same settings with your own image and PSF. Leave `--tilesize`
unset, since an explicit layout bypasses automatic PSF compression.

```sh
deconlynx --gpu --cuda-profile --cuda-fft-auto --iter 50 --float --threads 10 --noplan --bq 2 --verbose 0 --out result.tif image.tif psf.tif
```

| 92-plane run | Measurement |
|---|---:|
| FFT grid | 2464 × 2464 × 168 |
| PSF spectrum, dense → packed | 3,894 → 3,074 MiB |
| Boundary weights, packed | 903 MiB |
| GPU buffers and cuFFT workspace | 21,406 MiB |
| Free VRAM after setup | 1,621 MiB |

Check `CUDA auto:` for the tile count and `CUDA PSF spectrum:` and
`CUDA weights:` for storage modes and device bytes. Both environment
variables below default to `auto`; no extra switch is needed.

| Environment variable | `dense` | `packed` |
|---|---|---|
| `DW_CUDA_WEIGHTS` | Require FP32 weights without packing | Request packed weights |
| `DW_CUDA_PSF_SPECTRUM` | Disable PSF packing | Try both packed caches first, then fall back to ordinary planning |

These settings do not change CPU or OpenCL processing. BQ 0 uses no
boundary weights. See [CUDA storage and fallback details](CUDA-WSL.md#lossless-psf-spectrum).

### Persistent CUDA tuning cache

With `--cuda-fft-auto`, subsequent processes can reuse the winning grid,
work buffer mode and measured pair time for ordinary spectrum storage.
Packed PSF trials are measured again because different PSFs of the same
shape can compress differently. The ordinary cache key includes
the requested work buffer policy, GPU UUID,
cuFFT and CUDA driver API versions, source dimensions, tile padding,
boundary quality, tile dimensions and minimum FFT dimensions (including
effective PSF support). Cached decisions are not cuFFT plans or images.
The planner still checks each candidate layout against free memory and queries
the winning grid's workspace. It retunes if that grid no longer fits or
a previously budget-rejected candidate becomes eligible. Look for
`CUDA FFT disk hit:` in the log.

- Windows: `%LOCALAPPDATA%\Deconwolf\cuda-fft`.
- Linux/WSL: `$XDG_CACHE_HOME/deconwolf/cuda-fft` or
  `~/.cache/deconwolf/cuda-fft`.
- Set `DW_CUDA_FFT_CACHE` to a writable directory to override the location,
  or to `off` to bypass disk reads and writes. In-process reuse remains active.
  Use a fresh directory to force new timings. Missing, malformed or
  inaccessible records fall back to normal tuning.

**Extra padding or different tiles can change the reconstruction**, including
boundary weights, tile seams and the starting estimate. Timing noise can
also change the winning grid or layout.
Leave this option off for the original grid or reproducible comparisons.
It does not affect periodic boundaries (`--bq 0`), CPU or OpenCL execution.
The separate `--noplan` option controls FFTW, not cuFFT tuning.

## Citation and license

If you use DeconLynx in research, cite the original Deconwolf paper[^1]
and identify the DeconLynx commit you ran. For reproducibility, record the
selected backend, completed update count, boundary quality, FFT grid and
tile layout from the run log. See [AUTHORS.md](AUTHORS.md) for attribution
and [LICENSE](LICENSE) for the GNU GPL version 3 terms.

The [original documentation](https://elgw.github.io/deconwolf/),
[Windows releases](https://github.com/elgw/deconwolf/releases) and
[showcases](https://deconwolf.fht.org/) refer to upstream Deconwolf.

[^1]: E. Wernersson et al. "Deconwolf enables high-performance
    deconvolution of widefield fluorescence microscopy images", in
    Nature Methods, 2024, [doi](https://doi.org/10.1038/s41592-024-02294-7)
