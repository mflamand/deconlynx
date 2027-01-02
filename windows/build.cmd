@echo off
setlocal
rem Keep generated objects and executables separate from the tested original.
set "SRC=%~dp0..\src"
if not defined DW_TOOLS set "DW_TOOLS=%~dp0..\..\native-win"
if not defined CUDA_PATH exit /b 1
if not defined DW_ARCH set "DW_ARCH=sm_86"
rem Optional absolute paths let compiler comparisons share the same vcpkg
rem tree without replacing the working compiler, its objects or its runtime.
if not defined DW_NATIVE_BUILD set "DW_NATIVE_BUILD=%~dp0..\build\native"
if not defined DW_LLVM_ROOT set "DW_LLVM_ROOT=%DW_TOOLS%\llvm"
if not exist "%DW_NATIVE_BUILD%" mkdir "%DW_NATIVE_BUILD%" || exit /b 1
cd /d "%DW_NATIVE_BUILD%" || exit /b 1
if not defined VSROOT for /f "usebackq tokens=*" %%v in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%v"
if not defined VSROOT exit /b 1
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
set "DEP=%DW_TOOLS%\vcpkg_installed\x64-windows"
set "LLVM=%DW_LLVM_ROOT%"
if not exist "%LLVM%\bin\clang-cl.exe" exit /b 1
set "PATH=%LLVM%\bin;%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
rem Static cudart and delayed imports let CPU/OpenCL run without NVIDIA DLLs.
for %%d in ("%CUDA_PATH%\bin\x64\cufft64_*.dll" "%CUDA_PATH%\bin\cufft64_*.dll") do if exist "%%~fd" set "FFT_DLL=%%~fd"
if not defined FFT_DLL exit /b 1
for %%d in ("%FFT_DLL%") do set "FFT_NAME=%%~nxd"
if not exist obj mkdir obj
if not exist bin mkdir bin
if /i "%1"=="link" goto link
if /i "%1"=="c" goto ccode
rem Keep single-target builds fast. For distribution, embed native kernels
rem for CUDA 13.5 targets through sm_120 and only one forward JIT fallback.
set "GPU_FLAGS=-arch=%DW_ARCH%"
if /i not "%DW_ARCH%"=="universal" goto compile_cuda
set "GPU_FLAGS="
for %%a in (75 80 86 87 88 89 90 100 103 107 110 120) do call :add_target %%a
set "GPU_FLAGS=%GPU_FLAGS% -gencode=arch=compute_120,code=compute_120"
goto compile_cuda
:add_target
set "GPU_FLAGS=%GPU_FLAGS% -gencode=arch=compute_%1,code=sm_%1"
exit /b 0
:compile_cuda
nvcc -std=c++17 -O3 %GPU_FLAGS% -Xcompiler=/MD -c "%SRC%\shb_cuda.cu" -o obj\shb_cuda.obj || exit /b 1
if /i "%1"=="cuda" exit /b 0
:ccode
rem clang-cl supports GNU C features while retaining the MSVC ABI for nvcc.
set "FLAGS=/nologo /O2 /MD /DNDEBUG /DWINDOWS /DDW_CUDA /D_DEFAULT_SOURCE /D_CRT_SECURE_NO_WARNINGS /clang:-std=gnu17 /clang:-fopenmp /clang:-Wno-deprecated-declarations /clang:-Wno-unknown-pragmas"
set "FLAGS=%FLAGS% /DOPENCL /DVKFFT_BACKEND=3"
set "INCLUDE=%CUDA_PATH%\include;%SRC%\VkFFT\vkFFT;%DEP%\include;%SRC%\kdtree\include;%SRC%\trafo\src;%INCLUDE%"
pushd obj
rem Compile host C++ separately; the C-only flags below must not reach it.
rem Use the same dynamic MSVC runtime as the C and CUDA objects.
clang-cl /nologo /O2 /MD /DNDEBUG /DWINDOWS /DDW_CUDA /DOPENCL /std:c++20 /EHsc /Zc:__cplusplus /c "%SRC%\pipeline.cpp" /Fopipeline.obj || exit /b 1
clang-cl /nologo /O2 /MD /DNDEBUG /DWINDOWS /std:c++20 /EHsc /Zc:__cplusplus /c "%SRC%\cli_identity.cpp" /Focli_identity.obj || exit /b 1
clang-cl /nologo /O2 /MD /DNDEBUG /DWINDOWS /DDW_CUDA /std:c++20 /EHsc /Zc:__cplusplus /c "%SRC%\shb_host.cpp" /Foshb_host.obj || exit /b 1
clang-cl /nologo /O2 /MD /DNDEBUG /DWINDOWS /std:c++20 /EHsc /Zc:__cplusplus /c "%SRC%\opencl_host.cpp" /Foopencl_host.obj || exit /b 1
for %%f in (cl_util method_shb_cl method_shb_cl2) do (
  clang-cl %FLAGS% /c "%SRC%\%%f.c" /Fo%%f.obj || exit /b 1
)
for %%f in (deconwolf_cli dw dw_background dw_dots dw_imshift dw_maxproj dw_psf dw_psf_sted dw_tiff_merge dw_png dw_util dw_nuclei dw_align_dots fim fim_tiff ftab method_identity method_rl method_shb tiling fft gmlfit sparse_preprocess sparse_preprocess_cli quickselect npio qalign) do (
  clang-cl %FLAGS% /c "%SRC%\%%f.c" /Fo%%f.obj || exit /b 1
)
for %%f in (kdtree pqheap quickselect) do (
  clang-cl %FLAGS% /c "%SRC%\kdtree\src\%%f.c" /Fokd_%%f.obj || exit /b 1
)
lib /nologo /out:kd.lib kd_*.obj || exit /b 1
for %%f in (entropy ftab gini sortbox trafo trafo_util qsort) do (
  clang-cl %FLAGS% /c "%SRC%\trafo\src\%%f.c" /Fotr_%%f.obj || exit /b 1
)
lib /nologo /out:tr.lib tr_*.obj || exit /b 1
popd
:link
setlocal EnableDelayedExpansion
set "OBJS="
for /f %%i in ('dir /b obj\*.obj ^| findstr /v /b /c:"deconwolf_cli.obj" /c:"tr_" /c:"kd_"') do set "OBJS=!OBJS! obj\%%i"
rem Archive only engine objects, so another front end can supply main.
lib /nologo /out:obj\dw_engine.lib !OBJS! || exit /b 1
set "ENGINE_LIBS=obj\dw_engine.lib obj\kd.lib obj\tr.lib /LIBPATH:"%DEP%\lib" /LIBPATH:"%CUDA_PATH%\lib\x64" /LIBPATH:"%LLVM%\lib" cudart_static.lib cufft.lib OpenCL.lib delayimp.lib /DELAYLOAD:%FFT_NAME% /DELAYLOAD:OpenCL.dll libomp.lib fftw3f.lib fftw3.lib gsl.lib gslcblas.lib getopt.lib tiff.lib libpng16.lib z.lib"
link /NOLOGO /OPT:REF /OUT:bin\deconlynx.exe obj\deconwolf_cli.obj !ENGINE_LIBS! || exit /b 1
copy /y "%FFT_DLL%" bin\ >nul || exit /b 1
copy /y "%DEP%\bin\*.dll" bin\ >nul
copy /y "%LLVM%\bin\libomp.dll" bin\ >nul
rem Refresh the legacy name on every link, including link-only rebuilds.
rem A copy works in ZIP distributions without symlink permissions.
copy /b /y bin\deconlynx.exe bin\dw-cuda.exe >nul || exit /b 1
bin\deconlynx.exe --version
if errorlevel 1 exit /b 1
if /i "%2"=="test" (
  rem Keep the test main outside obj so it never enters the archive.
  clang-cl /nologo /O2 /MD /std:c17 /I"%SRC%" /c "%SRC%\..\util\check_engine.c" /Focheck_engine.obj || exit /b 1
  link /NOLOGO /OPT:REF /OUT:bin\dw_engine_test.exe check_engine.obj !ENGINE_LIBS! || exit /b 1
  bin\dw_engine_test.exe || exit /b 1
)
