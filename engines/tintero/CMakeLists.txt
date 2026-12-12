cmake_minimum_required(VERSION 3.24)
project(tintero LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "Target CUDA SM architecture (e.g. native, 86-real, 89-real)")
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)

set(ik2_kernel_sources
  src/ik2/ik2_kernels.cu
  src/ik2/ik2_attention_kernels.cu
  src/ik2/ik2_draft_kernels.cu
  src/ik2/ik2_matmul_kernels.cu
  src/ik2/ik2_sampling_kernels.cu
)
set(ik2_engine_sources
  src/ik2/ik2_main.cu
  src/ik2/ik2_prefill.cu
  src/ik2/ik2_decode.cu
)

add_library(ik2_kernels STATIC ${ik2_kernel_sources})
target_include_directories(ik2_kernels PUBLIC src/ik2)
target_link_libraries(ik2_kernels PUBLIC CUDA::cudart)

add_library(ik2_draft STATIC src/ik2/ik2_draft.cu)
target_link_libraries(ik2_draft PUBLIC ik2_kernels CUDA::cublas)

add_executable(tintero
  ${ik2_engine_sources}
  src/ik2/ik2_cpu.cpp
  src/qwen4/weights.cu
  src/qwen4/gpu_engine.cu
  src/qwen4/attention.cpp
  src/qwen4/recurrent.cpp
  src/qwen4/ple.cpp
  src/qwen4/moe.cpp
  src/qwen4/moe_cpu_avx.cpp
  src/qwen4/model.cpp
  src/qwen4/protocol.cpp
)
target_link_libraries(tintero PRIVATE ik2_draft Threads::Threads CUDA::cuda_driver)
target_compile_definitions(tintero PRIVATE TINTERO_QWEN4_CUDA=1)

find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_sources(tintero PRIVATE src/ik2/ik2_cpu_deep.cpp)
  set(_cpu_simd_flags "-mavx2;-mfma;-mf16c;-ffp-contract=off")
  if(EXISTS "/proc/cpuinfo")
    file(READ "/proc/cpuinfo" _cpuinfo_txt)
    if(_cpuinfo_txt MATCHES "avx_vnni")
      list(APPEND _cpu_simd_flags "-mavxvnni")
    endif()
  endif()
  set_source_files_properties(src/ik2/ik2_cpu_deep.cpp src/qwen4/moe_cpu_avx.cpp PROPERTIES
    COMPILE_OPTIONS "${_cpu_simd_flags}")
  target_compile_definitions(tintero PRIVATE IK2_HOST_AVX2=1)
  target_link_libraries(tintero PRIVATE OpenMP::OpenMP_CXX)
endif()
