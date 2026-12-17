cmake_minimum_required(VERSION 3.24)
project(strata_minicpm5 LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(minicpm5_avx512 STATIC minicpm5_cpu_avx512.cpp)
target_compile_options(minicpm5_avx512 PRIVATE
  -O3 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512vbmi -mfma -mf16c)

add_executable(strata-minicpm5
  minicpm5_main.cpp
  minicpm5_kernels.cu
    minicpm5_dspark.cu
)
set_target_properties(strata-minicpm5 PROPERTIES
  CUDA_ARCHITECTURES "75"
  CUDA_SEPARABLE_COMPILATION OFF
)
target_compile_options(strata-minicpm5 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=x86-64-v3 -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
)
target_link_libraries(strata-minicpm5 PRIVATE
  minicpm5_avx512
  CUDA::cudart
  CUDA::cublas
  Threads::Threads
)
