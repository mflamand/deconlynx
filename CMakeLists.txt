#
#  This is a file to be interpreted by cmake (https://cmake.org/)
#  Please note that all dependencies have to be available first.
#  See also INSTALL.md
#
# Typical Usage
#
#   mkdir build
#   cd build
#   cmake ..
#   cmake --build .
#
#   Either install directly with
#   cmake --install .
#   which will install into /usr/local/
#   or possibly set the prefix yourself, using, e.g.
#   cmake --install . --prefix='/usr/'
#
#   Or produce a package that can be installed with the
#   system package manager, for example
#   cpack -G RPM
#   cpack -G DEB
#
#
#  On Windows, use:
#
#   mkdir build
#   cd build
#   cmake `-T ClangCL -A x64` ..
#   cmake --build .
#
# Variations/Options
# - On Windows, use
# - To Specify the compiler:
#   CC=clang cmake ..
# - To see command lines:
#   cmake -DCMAKE_VERBOSE_MAKEFILE:BOOL=ON ..
# - See what is defined with
#   cmake -L . or cmake --LAH .
#
#
# cmake documentation and tutorials:
# https://cmake.org/cmake/help/latest/
# https://cliutils.gitlab.io/modern-cmake/
#

# TODO:
# Check https://learn.microsoft.com/en-us/cpp/error-messages/compiler-warnings/compiler-warning-level-3-c4996?view=msvc-170

# CMake 3.21 adds C_STANDARD 17. Keep the three language modes independent.
cmake_minimum_required(VERSION 3.21)

project(deconwolf
  DESCRIPTION "Deconvolution of wide field images"
  VERSION 0.4.7
  LANGUAGES C CXX)

option (ENABLE_GPU "Enable GPU/OpenCL" ON)
option (ENABLE_CUDA "Build the NVIDIA cuFFT SHB backend" OFF)
option (ENABLE_NATIVE_OPTIMIZATION "Enable non-portable optimizations" OFF)

# UNIX, WIN32, WINRT, CYGWIN, APPLE are environment variables
# as flags set by default system
if(UNIX)
  add_definitions(-DUNIX)
elseif(WIN32)
  add_definitions(-DWINDOWS)
endif()

#
# Default build type is RELEASE
#
# Set at command line with commands like:
# cmake .. -DCMAKE_BUILD_TYPE=Debug
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

if (NOT CMAKE_BUILD_TYPE MATCHES Debug)
  add_definitions(-DNDEBUG)
endif()

set(dw_SOURCES
  src/cli_identity.cpp
  src/shb_host.cpp
  src/pipeline.cpp
  src/dw.c
  src/dw_background.c
  src/dw_dots.c
  src/dw_imshift.c # kdtree
  src/dw_maxproj.c
  src/dw_psf.c
  src/dw_psf_sted.c
  src/dw_tiff_merge.c
  src/dw_png.c
  src/dw_util.c
  src/dw_nuclei.c # trafo
  src/dw_align_dots.c # kdtree
  src/fim.c
  src/fim_tiff.c
  src/ftab.c
  src/method_identity.c
  src/method_rl.c
  src/method_shb.c
  src/tiling.c
  src/fft.c
  src/gmlfit.c
  src/sparse_preprocess.c
  src/sparse_preprocess_cli.c
  src/quickselect.c
  src/dw_align_dots.c
  src/npio.c
  src/qalign.c)

set(dw_bw_SOURCES
    src/bw_gsl.c
    src/dw_bwpsf.c
    src/dw_util.c
    src/fft.c
    src/fim.c
    src/fim_tiff.c
    src/li.c
    src/ftab.c
    src/lanczos.c
    src/quickselect.c
  src/npio.c)

  if(UNIX)
    set(dw_SOURCES ${dw_SOURCES} src/dw_nuclei.c)
  endif()

  # Both front ends link the same kernels; main belongs only to the CLI.
  add_library(dw_engine STATIC ${dw_SOURCES})
  target_include_directories(dw_engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
  add_executable(dw src/deconwolf_cli.c)
  target_link_libraries(dw PRIVATE dw_engine)
  add_executable(dw_engine_test EXCLUDE_FROM_ALL util/check_engine.c)
  target_link_libraries(dw_engine_test PRIVATE dw_engine)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Keep --target dw for existing build scripts, but link one real binary.
    # A relative link remains valid when the bin directory is relocated.
    set_target_properties(dw PROPERTIES OUTPUT_NAME deconlynx)
    add_custom_command(TARGET dw POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E create_symlink
              "$<TARGET_FILE_NAME:dw>" "$<TARGET_FILE_DIR:dw>/dw"
      VERBATIM)
  else()
    set_target_properties(dw PROPERTIES VERSION ${PROJECT_VERSION})
  endif()

  add_executable(dw_bw ${dw_bw_SOURCES})
  # C sources rely on GNU extensions. Do not pass C flags to C++ or nvcc,
  # or change the language defaults of the bundled C libraries.
  set_target_properties(dw dw_engine dw_bw PROPERTIES
    C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS YES)
  set_target_properties(dw_engine PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
  set_target_properties(dw_bw PROPERTIES VERSION ${PROJECT_VERSION})
  target_compile_definitions(dw_bw PUBLIC STANDALONE) # set -DSTANDALONE

  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/src/dw_version.h.in
    ${CMAKE_CURRENT_SOURCE_DIR}/src/dw_version.h)

  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/doc/gh-pages/source/version.rst.in
    ${CMAKE_CURRENT_SOURCE_DIR}//doc/gh-pages/source/version.rst)


  #
  # kdtree
  #
  add_subdirectory("src/kdtree/")
  target_include_directories(dw_engine PUBLIC "src/kdtree/include/")
  target_link_directories(dw_engine PUBLIC "src/kdtree/")
  target_link_libraries(dw_engine PRIVATE kdtree)

  #
  # trafo
  #
  add_subdirectory("src/trafo")
  target_include_directories(dw_engine PUBLIC "src/trafo/src/")
  target_link_directories(dw_engine PUBLIC "src/trafo/")
  target_link_libraries(dw_engine PRIVATE trafo)

  #
  # Parse version number from src/dw_version.h
  #

  file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/src/dw_version.h DW_VERSION_MAJOR
    REGEX "#define[ ]+DW_VERSION_MAJOR[ ]+\"[0-9]+\"")
  string(REGEX MATCH "\"([0-9]+)\"" _ ${DW_VERSION_MAJOR})
  set(DW_VERSION_MAJOR "${CMAKE_MATCH_1}")

  file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/src/dw_version.h DW_VERSION_MINOR
    REGEX "#define[ ]+DW_VERSION_MINOR[ ]+\"[0-9]+\"")
  string(REGEX MATCH "\"([0-9]+)\"" _ ${DW_VERSION_MINOR})
  set(DW_VERSION_MINOR "${CMAKE_MATCH_1}")

  file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/src/dw_version.h DW_VERSION_PATCH
    REGEX "#define[ ]+DW_VERSION_PATCH[ ]+\"[0-9]+\"")
  string(REGEX MATCH "\"([0-9]+)\"" _ ${DW_VERSION_PATCH})
  set(DW_VERSION_PATCH "${CMAKE_MATCH_1}")

  project(deconwolf VERSION "${DW_VERSION_MAJOR}.${DW_VERSION_MINOR}.${DW_VERSION_PATCH}")

  #
  # Set MSVC runtime to MultiThreaded (/MT)
  #

  if(WIN32)
    cmake_policy(SET CMP0091 NEW)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  endif()

  #
  # Link time optimization
  #

  # https://cmake.org/cmake/help/latest/module/CheckIPOSupported.html
  include(CheckIPOSupported)
  check_ipo_supported(RESULT result OUTPUT output)
  if(result)
    message("Enabling IPO")
    set_property(TARGET dw dw_engine PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    set_property(TARGET dw_bw PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_JOBS 8)
  else()
    message(WARNING "IPO is not supported: ${output}")
  endif()

  #
  # Architecture optimizations
  #
  if(ENABLE_NATIVE_OPTIMIZATION)
    include(CheckCCompilerFlag)
    CHECK_C_COMPILER_FLAG("-march=native" COMPILER_SUPPORTS_MARCH_NATIVE)
    if(COMPILER_SUPPORTS_MARCH_NATIVE)
      set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=native")
    endif()
    CHECK_C_COMPILER_FLAG("-mtune=native" COMPILER_SUPPORTS_MTUNE_NATIVE)
    if(COMPILER_SUPPORTS_MTUNE_NATIVE)
      set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mtune=native")
    endif()
  endif()

  #
  # Getopt
  #
  if(WIN32)
    # find_path(GETOPT_INCLUDE_DIR getopt.h)
    find_library(GETOPT_LIBRARY getopt)
    message("getopt found at: ${GETOPT_LIBRARY}")
    SET(CMAKE_EXE_LINKER_FLAGS  "${CMAKE_EXE_LINKER_FLAGS} ${GETOPT_LIBRARY}")
  endif()

  #
  # FFTW3
  #
  set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/util/findFFTW)
  if(UNIX)
    find_package(FFTW REQUIRED FLOAT_LIB FLOAT_OPENMP_LIB)
  else()
    find_package(FFTW REQUIRED FLOAT_LIB)
  endif()
  target_link_libraries(dw_engine PUBLIC FFTW::Double)
  target_link_libraries(dw_engine PUBLIC FFTW::Float)


  target_link_libraries(dw_bw PRIVATE FFTW::Float)

  if(UNIX)
    target_link_libraries(dw_bw PRIVATE FFTW::FloatOpenMP)
    target_link_libraries(dw_engine PUBLIC FFTW::FloatOpenMP)
  endif()


  # There is no _threads version or _omp version
  # on windows, multicore support should be baked
  # into the basic library.
  if(NOT WIN32)
    target_link_libraries(dw_engine PUBLIC FFTW::FloatOpenMP)
  endif()

  #
  # Math library, if needed
  #

  find_library(MATH_LIBRARY m)
  if(MATH_LIBRARY)
    target_link_libraries(dw_engine PRIVATE ${MATH_LIBRARY})
    target_link_libraries(dw_bw PRIVATE ${MATH_LIBRARY})
  endif()

  #
  # TIFF
  #
  find_package(TIFF)
  target_link_libraries(dw_engine PRIVATE ${TIFF_LIBRARIES})
  target_link_libraries(dw_bw PRIVATE ${TIFF_LIBRARIES})

  #
  # Gnu Scientific Library
  #
  find_package(GSL)
  target_link_libraries(dw_engine PRIVATE ${GSL_LIBRARIES})
  target_link_libraries(dw_bw PRIVATE ${GSL_LIBRARIES})

  #
  # OpenCL
  #
  # https://cmake.org/cmake/help/latest/module/FindOpenCL.html

  if (ENABLE_GPU)
    find_package(OpenCL)
    if(OpenCL_FOUND)
      message("Will use OpenCL")
      target_link_libraries(dw_engine PUBLIC OpenCL::OpenCL)
      add_definitions(-DOPENCL)
      add_definitions(-DVKFFT_BACKEND=3)
      target_include_directories(dw_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/VkFFT/vkFFT/)
      target_sources(dw_engine PRIVATE src/cl_util.c src/opencl_host.cpp)
      target_sources(dw_engine PRIVATE src/method_shb_cl.c)
      target_sources(dw_engine PRIVATE src/method_shb_cl2.c)
    else()
      message("No OpenCL :(")
    endif()
  endif()


  #
  # OpenMP
  #
  #  https://cmake.org/cmake/help/v3.9/module/FindOpenMP.html
  find_package(OpenMP)
  if(OpenMP_C_FOUND)
    message("Found OpenMP")
    target_link_libraries(dw_engine PUBLIC OpenMP::OpenMP_C)
    target_link_libraries(dw_bw PRIVATE OpenMP::OpenMP_C)
  endif()

  #
  # LibPNG
  #
  find_package(PNG)
  target_link_libraries(dw_engine PRIVATE PNG::PNG)


  #include(FindPNG)
  #if(PNG_FOUND)
  #  message("Found libPNG")
  #  target_link_libraries(dw PRIVATE ${PNG_LIBRARIES})
  #  target_include_directories(dw PRIVATE ${PNG_INCLUDE_DIRS})
  #else()
  #  message("libPNG not found")
  #endif()



  # Enable -flto (GCC) and similar if available, see
  # https://cmake.org/cmake/help/latest/policy/CMP0069.html
  check_ipo_supported(RESULT result)
  if(result)
    message("Enabling IPO")
    set_property(DIRECTORY PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
  endif()

  # Keep CUDA opt-in: CPU/OpenCL users need neither nvcc nor the CUDA runtime.
  # The C sources only see the small C ABI; nvcc compiles the kernels separately.
  if(ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(dw_cuda STATIC src/shb_cuda.cu)
    set_target_properties(dw_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
                          INTERPROCEDURAL_OPTIMIZATION FALSE)
    # On Linux, prefer static CUDA libraries so CPU/OpenCL can start even
    # when the machine has no toolkit or driver. The driver is probed later.
    if(UNIX AND TARGET CUDA::cufft_static AND TARGET CUDA::cudart_static)
      set_target_properties(dw dw_engine dw_engine_test dw_cuda PROPERTIES CUDA_RUNTIME_LIBRARY Static)
      # Static cuFFT includes relocatable callback code. Resolve its device
      # registration symbols before the host linker builds the C executable.
      set_target_properties(dw_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
      set_target_properties(dw dw_engine_test PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
      target_link_libraries(dw_cuda PRIVATE CUDA::cufft_static CUDA::cudart_static ${CMAKE_DL_LIBS})
    else()
      target_link_libraries(dw_cuda PRIVATE CUDA::cufft CUDA::cudart ${CMAKE_DL_LIBS})
    endif()
    target_link_libraries(dw_engine PRIVATE dw_cuda)
    target_compile_definitions(dw_engine PUBLIC DW_CUDA)
  endif()
  set(CMAKE_BUILD_WITH_INSTALL_RPATH 1)

  include(GNUInstallDirs)
  install(TARGETS dw)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Install the link itself, so --prefix, DESTDIR and packaging all work.
    install(PROGRAMS "$<TARGET_FILE_DIR:dw>/dw" DESTINATION "${CMAKE_INSTALL_BINDIR}")
    install(FILES "${CMAKE_SOURCE_DIR}/doc/man/dw.1"
      DESTINATION "${CMAKE_INSTALL_MANDIR}/man1/" RENAME deconlynx.1)
  endif()
  install(TARGETS dw_bw)
  install(FILES "${CMAKE_SOURCE_DIR}/doc/man/dw.1"
    DESTINATION "${CMAKE_INSTALL_MANDIR}/man1/" )
  install(FILES "${CMAKE_SOURCE_DIR}/doc/man/dw_bw.1"
    DESTINATION "${CMAKE_INSTALL_MANDIR}/man1/" )


  # Install generators
  # Debian
  # https://cmake.org/cmake/help/latest/cpack_gen/deb.html
  # RPM
  # https://cmake.org/cmake/help/latest/cpack_gen/rpm.html
  # Windows
  # https://cmake.org/cmake/help/latest/cpack_gen/nsis.html
  # Macos
  # https://cmake.org/cmake/help/latest/cpack_gen/bundle.html
  #

  # https://cmake.org/cmake/help/book/mastering-cmake/chapter/Packaging%20With%20CPack.html


  SET(CPACK_DEBIAN_PACKAGE_MAINTAINER "Erik Wernersson")
  # resolve dependencies automatically
  set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ON)
  set(CPACK_DEBIAN_PACKAGE_HOMEPAGE "https://www.github.com/elgw/deconwolf/")
  SET(CPACK_DEBIAN_PACKAGE_SECTION "science")
  INCLUDE(CPack)

# The produced deb files are not perfectly portable,
# dpkg -I ./deconwolf-0.3.8-Linux.deb
# reveals ocl-icd-libopencl1-amdgpu-pro
