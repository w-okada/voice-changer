cmake_minimum_required(VERSION 3.20)
project(rvc_native C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

# Default ISA (no -march=native).  Override with -DRVCN_ARCH_FLAGS="-march=native".
#   x86-64          : AVX2 + FMA + F16C
#   AArch64 (Apple) : -mcpu=apple-m1 (every Apple-silicon Mac; newer -mcpu values can be tried with the override)
#   AArch64 (other) : -march=armv8-a.  NEON, fused multiply-add and the fp16 <-> fp32 conversions are all part of
#                     base ARMv8.0; the half-precision *arithmetic* extension (+fp16) is not used.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" OR CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
  if(APPLE)
    set(RVCN_DEFAULT_ARCH_FLAGS "-mcpu=apple-m1")
  else()
    set(RVCN_DEFAULT_ARCH_FLAGS "-march=armv8-a")
  endif()
else()
  set(RVCN_DEFAULT_ARCH_FLAGS "-mavx2;-mfma;-mf16c")
endif()
set(RVCN_ARCH_FLAGS "${RVCN_DEFAULT_ARCH_FLAGS}" CACHE STRING "ISA flags")

add_library(rvcn INTERFACE)
target_include_directories(rvcn INTERFACE include)
target_compile_options(rvcn INTERFACE ${RVCN_ARCH_FLAGS} -ffp-contract=off -Wall -Wextra)
find_package(Threads REQUIRED)
target_link_libraries(rvcn INTERFACE Threads::Threads)

# C API: librvcn.a / librvcn.so (only the rvcn_* symbols are exported from the shared library)
add_library(rvcn_static STATIC src/rvcn_c.cpp src/rvcn_stream.cpp)
target_link_libraries(rvcn_static PRIVATE rvcn)
target_include_directories(rvcn_static PUBLIC include)
set_target_properties(rvcn_static PROPERTIES OUTPUT_NAME rvcn POSITION_INDEPENDENT_CODE ON
                      CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
add_library(rvcn_shared SHARED src/rvcn_c.cpp src/rvcn_stream.cpp)
target_link_libraries(rvcn_shared PRIVATE rvcn)
target_include_directories(rvcn_shared PUBLIC include)
set_target_properties(rvcn_shared PROPERTIES OUTPUT_NAME rvcn CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(rvcn_static PUBLIC ${CMAKE_DL_LIBS})
target_link_libraries(rvcn_shared PRIVATE ${CMAKE_DL_LIBS})
if(APPLE)
  # macOS linker: no version scripts; the hidden-visibility preset above already limits the exported symbols to the
  # rvcn_* functions.
else()
  target_link_options(rvcn_shared PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL
                      -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/rvcn.map)
endif()

# ---- check tools (tools/) ----
# Checkpoint inspector / parser check
add_executable(rvcn_pth tools/rvcn_pth.cpp)
target_link_libraries(rvcn_pth PRIVATE rvcn)

# Sample-rate converter of the core API on its own (characteristics, call-pattern independence)
add_executable(rvcn_resample tools/rvcn_resample.cpp)
target_link_libraries(rvcn_resample PRIVATE rvcn)

# Chunk join (SOLA + crossfade): synthetic signals, no model needed
add_executable(rvcn_sola tools/rvcn_sola.cpp)
target_link_libraries(rvcn_sola PRIVATE rvcn)

# Feature index (faiss IVF Flat file): reader and search check
add_executable(rvcn_index tools/rvcn_index.cpp)
target_link_libraries(rvcn_index PRIVATE rvcn)

# AstraF0 pitch estimator on its own (comparison with the reference implementation)
add_executable(rvcn_astraf0 tools/rvcn_astraf0.cpp)
target_link_libraries(rvcn_astraf0 PRIVATE rvcn)

# The frames protect acts on: synthetic pitch track and index, no model needed
add_executable(rvcn_voicing tools/rvcn_voicing.cpp)
target_link_libraries(rvcn_voicing PRIVATE rvcn)

# C API smoke test: a pure C caller of the static library
add_executable(rvcn_capi_test tools/rvcn_capi_test.c)
if(APPLE)
  target_link_libraries(rvcn_capi_test PRIVATE rvcn_static c++)
else()
  target_link_libraries(rvcn_capi_test PRIVATE rvcn_static stdc++ m)
endif()

# skip_tail of the CPU synthesizer against the full-length decode (bit-identical samples)
add_executable(rvcn_tail_check tools/rvcn_tail_check.cpp)
target_link_libraries(rvcn_tail_check PRIVATE rvcn)

# Incremental computation of the causal HuBERT (lite mode 2) against a single pass
add_executable(rvcn_causal_check tools/rvcn_causal_check.cpp)
target_link_libraries(rvcn_causal_check PRIVATE rvcn)

# Core API (all backends) through the static library only
add_executable(rvcn_stream_tool tools/rvcn_stream_tool.cpp)
target_link_libraries(rvcn_stream_tool PRIVATE rvcn_static)
target_compile_options(rvcn_stream_tool PRIVATE -Wall -Wextra)
# the executable must export nothing, but dladdr() has to resolve the address of a function inside it
set_target_properties(rvcn_stream_tool PROPERTIES ENABLE_EXPORTS OFF)

# Graphs of the GPU backends (include/rvcn/dml) evaluated by the CPU reference interpreter: no GPU needed
add_executable(rvcn_graph_check tools/rvcn_graph_check.cpp tools/alloc_counter.cpp)
target_link_libraries(rvcn_graph_check PRIVATE rvcn)
add_executable(rvcn_graph_check2 tools/rvcn_graph_check2.cpp tools/alloc_counter.cpp)
target_link_libraries(rvcn_graph_check2 PRIVATE rvcn)

# ROCm backend (Linux + AMD GPU): a separate shared library that librvcn loads at run time.  Needs no ROCm to build (its
# libraries are loaded at run time).  tools/build_rocm.sh builds the same targets without CMake.
option(RVCN_ROCM "build the ROCm backend library (librvcn_rocm.so) and its operator check" OFF)
if(RVCN_ROCM)
  add_library(rvcn_rocm SHARED src/rvcn_rocm_plugin.cpp)
  target_link_libraries(rvcn_rocm PRIVATE rvcn ${CMAKE_DL_LIBS})
  target_link_options(rvcn_rocm PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL)
  set_target_properties(rvcn_rocm PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  add_executable(rvcn_rocm_optest tools/rvcn_rocm_optest.cpp)
  target_link_libraries(rvcn_rocm_optest PRIVATE rvcn ${CMAKE_DL_LIBS})
endif()

# TensorRT backend (Linux + NVIDIA GPU).  Off by default: needs TensorRT-RTX 1.7.x and the CUDA 12.9 runtime headers /
# libraries, both unpacked somewhere (nothing system-wide).  tools/build_trt.sh builds the same targets without CMake.
#   cmake -DRVCN_TENSORRT=ON -DTENSORRT_RTX_ROOT=<...>/TensorRT-RTX-1.7.1.116 -DRVCN_CUDA_ROOT=<...>/cuda-12.9 ..
option(RVCN_TENSORRT "build the TensorRT backend library (librvcn_trt.so) and its operator check" OFF)
if(RVCN_TENSORRT)
  set(TENSORRT_RTX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../sdk/trt-cu129/TensorRT-RTX-1.7.1.116" CACHE PATH "TensorRT-RTX SDK")
  set(RVCN_CUDA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../sdk/cuda-12.9" CACHE PATH "CUDA 12.9 (include, lib)")
  # The TensorRT backend of the C API: a separate shared library, loaded by librvcn at run time (dlopen), so that
  # the main library has no TensorRT / CUDA dependency.  RUNPATH: its own directory first (redistribution: put the
  # TensorRT-RTX and CUDA runtime libraries next to it), then the SDK directories of this build.
  add_library(rvcn_trt SHARED src/rvcn_trt_plugin.cpp)
  target_link_libraries(rvcn_trt PRIVATE rvcn tensorrt_rtx cudart)
  target_include_directories(rvcn_trt SYSTEM PRIVATE ${TENSORRT_RTX_ROOT}/include ${RVCN_CUDA_ROOT}/include)
  target_compile_options(rvcn_trt PRIVATE -Wno-deprecated-declarations)
  target_link_directories(rvcn_trt PRIVATE ${TENSORRT_RTX_ROOT}/lib ${RVCN_CUDA_ROOT}/lib)
  target_link_options(rvcn_trt PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL -Wl,--enable-new-dtags)
  set_target_properties(rvcn_trt PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
                        BUILD_RPATH "$ORIGIN;${TENSORRT_RTX_ROOT}/lib;${RVCN_CUDA_ROOT}/lib")
  foreach(t rvcn_trt_optest)
    add_executable(${t} tools/${t}.cpp tools/alloc_counter.cpp)
    target_include_directories(${t} SYSTEM PRIVATE ${TENSORRT_RTX_ROOT}/include ${RVCN_CUDA_ROOT}/include)
    target_compile_options(${t} PRIVATE -Wno-deprecated-declarations)
    target_link_directories(${t} PRIVATE ${TENSORRT_RTX_ROOT}/lib ${RVCN_CUDA_ROOT}/lib)
    target_link_libraries(${t} PRIVATE rvcn tensorrt_rtx cudart)
    set_target_properties(${t} PROPERTIES BUILD_RPATH "${TENSORRT_RTX_ROOT}/lib;${RVCN_CUDA_ROOT}/lib")
  endforeach()
endif()
