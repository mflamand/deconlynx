# Deconwolf

Deconwolf[^1] performs 3-D deconvolution of wide-field fluorescence images.
This experimental `cuda-wsl` branch adds NVIDIA CUDA support and automatic
backend selection. See the [build and validation guide](CUDA-WSL.md) for
WSL2 and native Windows. The upstream installers do not include these changes.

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
& "$env:DW_NATIVE_BUILD\bin\dw-cuda.exe" --version
```

### One Windows executable for multiple NVIDIA GPUs

With the same LLVM and vcpkg setup, use the following settings instead
of a single GPU target. Run a full build so the CUDA object is regenerated.

```powershell
$env:DW_ARCH = 'universal'
$env:DW_NATIVE_BUILD = Join-Path $PWD.Path 'build\native-universal'
.\windows\build.cmd
if ($LASTEXITCODE) { throw 'Universal build failed' }
& "$env:DW_NATIVE_BUILD\bin\dw-cuda.exe" --version
```

This preset targets CUDA Toolkit 13.5. It embeds native kernels for
`sm_75`, `sm_80`, `sm_86`, `sm_87`, `sm_88`, `sm_89` (RTX 2000 Ada),
`sm_90`, `sm_100`, `sm_103`, `sm_107`, `sm_110` and `sm_120`, plus
`compute_120` PTX for compatible newer GPUs. Older toolkits may not
recognize every target. For a faster local build, set a single target
such as `sm_89` instead.

Copy the entire `bin` directory, not just `dw-cuda.exe`. The destination
needs a compatible NVIDIA driver for CUDA and the x64 Visual C++ runtime.
Use `--method shbcuda` to test CUDA without automatic fallback. The
Windows executable is not a Linux or WSL build.

## Automatic GPU selection

Use `--gpu` to let Deconwolf choose a backend for SHB deconvolution.
Without `--gpu` or an explicit method, Deconwolf runs on the CPU.

```bash
dw --gpu --iter 20 --float --out result.tif image.tif psf.tif
```

In the PowerShell session above, replace `dw` with
`& "$env:DW_NATIVE_BUILD\bin\dw-cuda.exe"`. With the default Windows
build directory, use `.\build\native\bin\dw-cuda.exe` from the repository
root. Replace `image.tif` and `psf.tif` with
your image stack and point spread function.

Deconwolf tries the backends included in your build in this order:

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
for diagnostic switches and the `--cuda-latest` iteration convention.

### Experimental CUDA FFT tuning

Add `--cuda-fft-auto` to a CUDA-enabled build, for example:

```sh
dw --gpu --cuda-fft-auto --cuda-latest --iter 50 --float --noplan --bq 1 --out tuned.tif image.tif psf.tif
```

Without an explicit `--tilesize`, this option compares the first two
feasible XY layouts, starting with the whole volume. For every distinct
tile shape (including overlap and the locally cropped PSF), CUDA tests the
original FFT grid and nearby padded sizes against the VRAM budget. It times
one warm-up and three forward/inverse pairs per viable grid, then sums the
best pair times across **all** tiles, counting repeated shapes each time.
The finer layout must save more than 10% of estimated FFT time to win.
This is a bounded search, not a guarantee of the shortest wall time:
CPU PSF setup, transfers, non-FFT kernels and disk I/O are not timed.

Use `--tilesize 0` to force untiled execution or a positive size to fix
the layout and tune only its FFT grids. As before, explicit layouts bypass
automatic tile sizing. BQ 1 keeps the original Z length; BQ 2 may pad all
three dimensions. Extra volume is capped at 20% per grid. The forward
and inverse cuFFT plans run serially and
share one workspace sized for the larger requirement, both in trials and
in reconstruction. Automatic sizing counts this buffer once and reserves
15% of free VRAM. Look for `CUDA joint trial:` to compare layouts and
`CUDA auto:` for the final choice. The log lists trial times, dimensions,
estimated peak memory and cache hits. The fastest FFT pair need not give
the fastest whole job, especially for short runs.

### Persistent CUDA tuning cache

With `--cuda-fft-auto`, subsequent processes reuse the winning grid and
measured pair time for each tile shape. The key includes the GPU UUID,
cuFFT and CUDA driver API versions, source dimensions, tile padding,
boundary quality, tile dimensions and minimum FFT dimensions (including
effective PSF support). Cached decisions are not cuFFT plans or images.
The planner still compares layouts, checks current free memory and queries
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

## Upstream resources

To get started, please see the [documentation](https://elgw.github.io/deconwolf/).

For Windows 11, Binaries/installers can be found at the [releases
page](https://github.com/elgw/deconwolf/releases).

A few showcases can be found at
[deconwolf.fht.org/](https://deconwolf.fht.org/).


[^1]: E. Wernersson et al. "Deconwolf enables high-performance
    deconvolution of widefield fluorescence microscopy images", in
    Nature Methods, 2024, [doi](https://doi.org/10.1038/s41592-024-02294-7)
