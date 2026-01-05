cmake_minimum_required(VERSION 3.24)
project(hello_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)

add_executable(hello_cuda
    src/beginning/vec_add.cu
    src/beginning/reduce_sum.cu
    src/beginning/matmul_tiled.cu
)

target_include_directories(hello_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Good defaults for perf + profiling
target_compile_options(hello_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

set_target_properties(hello_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)