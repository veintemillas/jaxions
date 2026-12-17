# basic setup for cmake
cmake_minimum_required(VERSION 3.10 FATAL_ERROR)
cmake_policy(VERSION 3.10)
set(CMAKE_INCLUDE_CURRENT_DIR ON)
set(CMAKE_INCLUDE_DIRECTORIES_PROJECT_BEFORE ON)
set(CMAKE_COLOR_MAKEFILE ON)
set(CMAKE_COLOR_MAKEFILE ON)
set(CMAKE_CXX_STANDARD_REQUIRED 17)
set(CMAKE_CXX_STANDARD 17)

set(DEFAULT_BUILD "RELEASE")
set(VALID_BUILDS DEVEL RELEASE DEBUG)
set(CMAKE_BUILD_TYPE "${DEFAULT_BUILD}" CACHE STRING  "Choose the type of build, options are: ${VALID_BUILDS}")
string(TOUPPER "${CMAKE_BUILD_TYPE}" CHECK_BUILD)
LIST(FIND VALID_BUILDS "${CHECK_BUILD}" CURRENT_BUILD)

if(CURRENT_BUILD LESS 0)
  message(SEND_ERROR "Please specify a valid CMAKE_BUILD_TYPE type! Valid build types are: " "${VALID_BUILDS}")
endif()

#
# PROJECT is Axions
#
project("AXIONS")
include(CTest)

#######################################################################
# Axions OPTIONS
# likely to be changed by users
#######################################################################

# build options
set(USE_GPU OFF CACHE BOOL "builds nVidia gpu support")
set(USE_GRAV OFF CACHE BOOL "builds dynamical Newtonian-gauge gravity support")
set(USE_AVX OFF CACHE BOOL "builds Avx support")
set(USE_AVX2 OFF CACHE BOOL "builds Avx2 support")
set(USE_AVX512 OFF CACHE BOOL "builds Avx-512 support")
set(USE_FMA OFF CACHE BOOL "builds Fma support")
set(HDF5_PARALLEL_COMPRESSION ON CACHE BOOL "uses experimental parallel compression, requires Hdf5 1.11.0")
set(USE_NYX_OUTPUT OFF CACHE BOOL "To produce Nyx-compatible files")

set(USE_PROP_RKN4 ON CACHE BOOL "RKN4 propagators")
set(USE_PROP_MLEAP OFF CACHE BOOL "multi leapfrog propagators")
set(USE_PROP_OM2 OFF CACHE BOOL "Omelyan 2 propagators")
set(USE_PROP_OM4 OFF CACHE BOOL "Omelyan 4 propagators")
set(USE_PROP_LEAP OFF CACHE BOOL "Leapfrog propagators")

set(USE_2DCYL OFF CACHE BOOL "Cylindrical 2D")
set(USE_PAXION_SMALL_X_POT OFF CACHE BOOL "Use leading small-x approximation for Paxion CPU potential")
set(USE_CYL_J0_VECTOR_CACHE OFF CACHE BOOL
    "Cache the complete cylindrical J0 transform table in a vector")

set(USE_NN_BINS OFF CACHE BOOL "Output occupation number bins")
set(USE_DISCRETE_K2_TABLE_IN_SPECTRUM OFF CACHE BOOL
    "Use the lap=1 lattice k^2 table in Cartesian Re/Im gradient spectra")

# do all the build definitions
#

find_package(MPI REQUIRED)
include_directories(SYSTEM ${MPI_CXX_INCLUDE_PATH})
find_package(HDF5 REQUIRED)
#find_package (HDF5 NAMES hdf5 COMPONENTS C STATIC)
#include_directories(SYSTEM ${HDF5_INCLUDE_DIR})


find_package(OpenMP REQUIRED)

find_library(FFTW_LIBRARY      NAMES fftw3 fftw           HINTS $ENV{FFTW_HOME}/lib $ENV{FFTW_HOME}/lib64)
find_library(FFTW_OMP_LIBRARY  NAMES fftw3_omp fftw_omp   PATHS $ENV{FFTW_HOME}/lib $ENV{FFTW_HOME}/lib64)
find_library(FFTW_MPI_LIBRARY  NAMES fftw3_mpi fftw_mpi   PATHS $ENV{FFTW_HOME}/lib $ENV{FFTW_HOME}/lib64)
find_library(FFTWF_LIBRARY     NAMES fftw3f fftwf         PATHS $ENV{FFTW_HOME}/lib $ENV{FFTW_HOME}/lib64)
find_library(FFTWF_OMP_LIBRARY NAMES fftw3f_omp fftwf_omp PATHS $ENV{FFTW_HOME}/lib $ENV{FFTW_HOME}/lib64)
find_library(FFTWF_MPI_LIBRARY NAMES fftw3f_mpi fftwf_mpi PATHS $ENV{FFTW_HOME}/lib $ENV{FFTW_HOME}/lib64)
#find_library(HDF5_LIBRARY      NAMES hdf5                 PATHS $ENV{HDF5_HOME}/lib)
find_library(GSL_LIBRARY       NAMES gsl                  PATHS $ENV{GSL_HOME}/lib)
find_library(GSL_CBLAS_LIBRARY NAMES gslcblas             PATHS $ENV{GSL_HOME}/lib)

if(${USE_GPU})
  add_definitions(-DUSE_GPU)
  add_definitions(-DTHRUST_IGNORE_CUB_VERSION_CHECK)
  set(GPU_ARCH sm_86 CACHE STRING "set the GPU architecture (default: sm_86)")
  set(GPU_COMP compute_86 CACHE STRING "set the GPU compute capability (default: compute_86)")
  set(DEFARCH "860")

  # Use modern CMake CUDA support
  find_package(CUDAToolkit REQUIRED)

  # Set CUDA compiler if not already set
  if(NOT CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER ${CUDAToolkit_NVCC_EXECUTABLE})
  endif()

  # Set CUDA architecture before enabling CUDA language
  set(CMAKE_CUDA_ARCHITECTURES "86" CACHE STRING "CUDA GPU architectures (e.g. 70;80;86)")

  # Enable CUDA language
  enable_language(CUDA)

  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  # Set CUDA compiler flags
  set(CMAKE_CUDA_FLAGS "-ftz=true -prec-div=false -prec-sqrt=false --expt-relaxed-constexpr -DCUB_IGNORE_DEPRECATED_API")

  set(CMAKE_CUDA_FLAGS_DEVEL "-O3 -lineinfo" CACHE STRING
      "Flags used by the CUDA compiler during regular development builds." FORCE )
  set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -w" CACHE STRING
    "Flags used by the CUDA compiler during release builds." FORCE )
  set(CMAKE_CUDA_FLAGS_HOSTDEBUG "-g -G" CACHE STRING
      "Flags used by the CUDA compiler during debug builds." FORCE )
endif()

#if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "MSVC")
#  # using Visual Studio C++
if(${USE_FMA})
  if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU" OR "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
    set(FMA_FLAGS "-mfma")
  elseif ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Intel")
    set(FMA_FLAGS "-fma")
  endif()
endif()

if(${USE_AVX512})
  if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU" OR "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
    set(AVX_FLAGS "-mavx512f")
  elseif ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Intel")
    set(AVX_FLAGS "-xcommon-avx512")
  endif()
elseif(${USE_AVX2})
  if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU" OR "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
    set(AVX_FLAGS "-mavx2")
  elseif ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Intel")
    set(AVX_FLAGS "-xcore-avx2")
  endif()
elseif(${USE_AVX})
  if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU" OR "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
    set(AVX_FLAGS "-mavx")
  elseif ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Intel")
    set(AVX_FLAGS "-xavx")
  endif()
elseif ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU" OR "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
    set(SSE_FLAGS "-msse4.1")
endif()

# AMReX
if(${USE_NYX_OUTPUT})
  # Add path where AMReX_Config.H and other generated headers live
  include_directories("$ENV{AMREX_LIBRARY_HOME}/include")

  # Also explicitly include tmp_install_dir/include if AMREX_LIBRARY_HOME isn't pointing there
  include_directories("/home/bonden/Salsa/axionyx_2.0/subprojects/amrex/tmp_install_dir/include")

  list(APPEND CMAKE_PREFIX_PATH "$ENV{AMReX_DIR}/Tools/CMake")
  find_package(AMReX REQUIRED NAMES "AMReX_" )
  find_library(AMReX_LIBRARY NAMES amrex PATHS "$ENV{AMREX_LIBRARY_HOME}/lib")
  set(NYX_FLAGS "-DUSE_NYX_OUTPUT")
endif()

# Propagators
set(PROP_FLAGS "")
if(${USE_PROP_RKN4})
  set(PROP_FLAGS "${PROP_FLAGS} -DUSE_PROP_RKN4")
endif()
if(${USE_PROP_MLEAP})
  set(PROP_FLAGS "${PROP_FLAGS} -DUSE_PROP_MLEAP")
endif()
if(${USE_PROP_LEAP})
  set(PROP_FLAGS "${PROP_FLAGS} -DUSE_PROP_LEAP")
endif()
if(${USE_PROP_OM2})
  set(PROP_FLAGS "${PROP_FLAGS} -DUSE_PROP_OM2")
endif()
if(${USE_PROP_OM4})
  set(PROP_FLAGS "${PROP_FLAGS} -DUSE_PROP_OM4")
endif()

if(USE_2DCYL)
  add_compile_definitions(USE_2DCYL)
endif()
if(USE_GRAV)
  add_compile_definitions(USE_GRAV)
endif()
if(USE_PAXION_SMALL_X_POT)
  add_compile_definitions(PAXION_POT_SMALL_X)
endif()
if(USE_CYL_J0_VECTOR_CACHE)
  add_compile_definitions(USE_CYL_J0_VECTOR_CACHE)
endif()
if(USE_DISCRETE_K2_TABLE_IN_SPECTRUM)
  add_compile_definitions(USE_DISCRETE_K2_TABLE_IN_SPECTRUM)
endif()

set(OUTPUT_FLAGS "")
if(${USE_NN_BINS})
  set(OUTPUT_FLAGS "${OUTPUT_FLAGS} -DUSE_NN_BINS")
endif()



set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS} ${AVX_FLAGS} ${SSE_FLAGS} ${FMA_FLAGS} ${NYX_FLAGS} ${PROP_FLAGS} ${OUTPUT_FLAGS} -mcmodel=medium -I${CMAKE_SOURCE_DIR}/include")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS} ${AVX_FLAGS} ${SSE_FLAGS} ${FMA_FLAGS} ${NYX_FLAGS} ${PROP_FLAGS} ${OUTPUT_FLAGS} -mcmodel=medium -I${CMAKE_SOURCE_DIR}/include")

if (${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wa,-q -lc++")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wa,-q -lc++")
endif()

set(CMAKE_CXX_FLAGS_DEVEL "-O3 -Wall" CACHE STRING
    "Flags used by the C++ compiler during regular development builds." FORCE )
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -w" CACHE STRING
    "Flags used by the C++ compiler during release builds." FORCE )
set(CMAKE_CXX_FLAGS_DEBUG "-Wall -g -fno-inline" CACHE STRING
    "Flags used by the C++ compiler during debug builds." FORCE )



include_directories("$ENV{FFTW_HOME}/include")
include_directories("$ENV{HDF5_HOME}/include")
include_directories("$ENV{GSL_HOME}/include")

include_directories(include)
if(${USE_GPU})
  include_directories(SYSTEM ${CUDAToolkit_INCLUDE_DIRS})
endif()

### add tests and library
add_subdirectory(lib)
add_subdirectory(test)
