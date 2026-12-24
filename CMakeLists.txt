cmake_minimum_required(VERSION 3.24)
project(parallel_imls VERSION 2.0.0 LANGUAGES CXX)
option(IMLS_CUDA "Build the CUDA methods (requires the NVIDIA CUDA Toolkit)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
find_package(OpenMP REQUIRED)

add_executable(imls_bench src/main.cpp src/cpu.cpp src/cpu_opt.cpp src/cpu_simd.cpp)
# Only the AVX2 kernel is compiled for AVX2; the binary checks the CPU before calling it.
set_source_files_properties(src/cpu_simd.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
target_include_directories(imls_bench PRIVATE include)
target_link_libraries(imls_bench PRIVATE OpenMP::OpenMP_CXX)
target_compile_definitions(imls_bench PRIVATE IMLS_VERSION="${PROJECT_VERSION}")
# No floating-point contraction on either side, so CPU and GPU evaluate the same arithmetic.
target_compile_options(imls_bench PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-ffp-contract=off>)

if(IMLS_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures (75 = RTX 2080 Ti)")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_sources(imls_bench PRIVATE src/cuda.cu)
  target_compile_definitions(imls_bench PRIVATE IMLS_HAS_CUDA=1)
  target_link_libraries(imls_bench PRIVATE CUDA::cudart)
  set_target_properties(imls_bench PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(imls_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;-lineinfo>)

  # Keeps the GPU busy before a timed run, so that it leaves its idle clock.
  add_executable(gpu_warm gpu_experiments/gpu_warm.cu)
  set_target_properties(gpu_warm PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()
