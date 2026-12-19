cmake_minimum_required(VERSION 3.28)

# The current implementation is compiled only for sm_89. Set and validate the
# architecture before CUDA compiler detection so CMake never injects a generic
# host-toolchain default or accepts an unsupported target.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures to build")
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "89")
  message(FATAL_ERROR
    "NInfer supports only CMAKE_CUDA_ARCHITECTURES=89; got "
    "'${CMAKE_CUDA_ARCHITECTURES}'")
endif()

project(ninfer LANGUAGES C CXX CUDA)

# --- Global settings ---------------------------------------------------------
option(NINFER_BUILD_APPS "Build the NInfer CLI and server" ON)
option(BUILD_TESTING "Build NInfer tests" OFF)
option(NINFER_BUILD_BENCHMARKS "Build NInfer benchmarks" OFF)
option(NINFER_BUILD_PYTHON "Build the in-process Python module (needs nanobind)" OFF)
option(NINFER_BUILD_QWEN3_8_27B "Build the Qwen3.8-27B target package" ON)
option(NINFER_BUILD_QWEN3_6_35B_A3B "Build the Qwen3.6-35B-A3B target package" OFF)
option(NINFER_BUILD_INKLING2_MINI "Build the Inkling 2 Mini target package" ON)
option(NINFER_BUILD_QWEN4_35B_A3B "Build the Qwen4-35B-A3B target package" ON)
option(NINFER_BUILD_MUSE_GLIMMER_1_5_30B "Build the Muse Glimmer 1.5 30B target package" ON)

# Any non-empty subset of packages composes the closed registry. A family runtime is compiled
# only when one of its packages is.
if(NOT NINFER_BUILD_QWEN3_8_27B AND NOT NINFER_BUILD_QWEN3_6_35B_A3B AND
   NOT NINFER_BUILD_INKLING2_MINI AND NOT NINFER_BUILD_QWEN4_35B_A3B AND
   NOT NINFER_BUILD_MUSE_GLIMMER_1_5_30B)
  message(FATAL_ERROR "At least one NInfer target package must be enabled")
endif()
set(NINFER_BUILD_QWEN3_8_FAMILY OFF)
if(NINFER_BUILD_QWEN3_8_27B OR NINFER_BUILD_QWEN3_6_35B_A3B)
  set(NINFER_BUILD_QWEN3_8_FAMILY ON)
endif()
set(NINFER_BUILD_QWEN4_FAMILY ${NINFER_BUILD_QWEN4_35B_A3B})
set(NINFER_BUILD_MUSE_GLIMMER_FAMILY ${NINFER_BUILD_MUSE_GLIMMER_1_5_30B})

add_compile_definitions(
  NINFER_BUILD_QWEN3_8_27B=$<BOOL:${NINFER_BUILD_QWEN3_8_27B}>
  NINFER_BUILD_QWEN3_6_35B_A3B=$<BOOL:${NINFER_BUILD_QWEN3_6_35B_A3B}>
  NINFER_BUILD_INKLING2_MINI=$<BOOL:${NINFER_BUILD_INKLING2_MINI}>
  NINFER_BUILD_QWEN4_35B_A3B=$<BOOL:${NINFER_BUILD_QWEN4_35B_A3B}>
  NINFER_BUILD_MUSE_GLIMMER_1_5_30B=$<BOOL:${NINFER_BUILD_MUSE_GLIMMER_1_5_30B}>
  NINFER_BUILD_MUSE_GLIMMER_FAMILY=$<BOOL:${NINFER_BUILD_MUSE_GLIMMER_FAMILY}>
  NINFER_BUILD_QWEN3_8_FAMILY=$<BOOL:${NINFER_BUILD_QWEN3_8_FAMILY}>
  NINFER_BUILD_QWEN4_FAMILY=$<BOOL:${NINFER_BUILD_QWEN4_FAMILY}>)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(MSVC)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
  add_compile_options(
    $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
  # CUDA's static runtime requests LIBCMT even when the application and vcpkg dependencies use
  # the project-wide /MD runtime. Keep one CRT in the final process.
  add_link_options(/NODEFAULTLIB:LIBCMT)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS cuda_link=1 heavy_cuda_compile=4)
  set(CMAKE_JOB_POOL_LINK cuda_link)
endif()

if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
  message(FATAL_ERROR
    "NInfer requires CUDA 12.8 or newer; found CUDA compiler "
    "${CMAKE_CUDA_COMPILER_VERSION}")
endif()

set(NINFER_BUILD_MEDIA_ACQUIRE OFF)
if(NINFER_BUILD_APPS OR BUILD_TESTING OR NINFER_BUILD_PYTHON)
  set(NINFER_BUILD_MEDIA_ACQUIRE ON)
endif()

set(NINFER_BUILD_PROMPT_INPUT OFF)
if(NINFER_BUILD_APPS)
  set(NINFER_BUILD_PROMPT_INPUT ON)
endif()

set(NINFER_BUILD_SERVE OFF)
if(NINFER_BUILD_APPS OR BUILD_TESTING OR NINFER_BUILD_PYTHON)
  set(NINFER_BUILD_SERVE ON)
endif()

find_package(CUDAToolkit REQUIRED)
# The Python module is a shared object loaded into processes that bring their own CUDA runtime
# (PyTorch ships one), so every archive it links must be position independent and it carries a
# private static runtime, hidden at its link, that never binds to another library's libcudart.
# Both runtimes then use the driver's primary context.
if(NINFER_BUILD_PYTHON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()
if(WIN32 OR NINFER_BUILD_PYTHON)
  set(NINFER_CUDART_TARGET CUDA::cudart_static)
else()
  set(NINFER_CUDART_TARGET CUDA::cudart)
endif()
if(WIN32 OR DEFINED VCPKG_TARGET_TRIPLET)
  find_package(FFMPEG REQUIRED)
  add_library(ninfer_ffmpeg_dependencies INTERFACE)
  target_include_directories(ninfer_ffmpeg_dependencies INTERFACE ${FFMPEG_INCLUDE_DIRS})
  target_link_directories(ninfer_ffmpeg_dependencies INTERFACE ${FFMPEG_LIBRARY_DIRS})
  target_link_libraries(ninfer_ffmpeg_dependencies INTERFACE ${FFMPEG_LIBRARIES})
  set(NINFER_FFMPEG_TARGET ninfer_ffmpeg_dependencies)
  if(NINFER_BUILD_MEDIA_ACQUIRE)
    find_package(CURL 7.85 REQUIRED)
    set(NINFER_CURL_TARGET CURL::libcurl)
  endif()
else()
  find_package(PkgConfig REQUIRED)
  if(NINFER_FFMPEG_LIBRARIES)
    add_library(ninfer_ffmpeg_dependencies INTERFACE)
    target_link_libraries(ninfer_ffmpeg_dependencies INTERFACE ${NINFER_FFMPEG_LIBRARIES})
    set(NINFER_FFMPEG_TARGET ninfer_ffmpeg_dependencies)
  else()
    pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
      libavformat>=60 libavcodec>=60 libavutil>=58 libswscale>=7)
    set(NINFER_FFMPEG_TARGET PkgConfig::FFMPEG)
  endif()
  if(NINFER_BUILD_MEDIA_ACQUIRE)
    if(NINFER_CURL_LIBRARY)
      add_library(ninfer_curl_dependency UNKNOWN IMPORTED)
      set_target_properties(ninfer_curl_dependency PROPERTIES
        IMPORTED_LOCATION "${NINFER_CURL_LIBRARY}")
      set(NINFER_CURL_TARGET ninfer_curl_dependency)
    else()
      pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
      set(NINFER_CURL_TARGET PkgConfig::LIBCURL)
    endif()
  endif()
endif()
if(NINFER_BUILD_SERVE)
  find_package(Threads REQUIRED)
endif()

# --- Subdirectories ----------------------------------------------------------
add_subdirectory(src)
if(NINFER_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
if(NINFER_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
if(NINFER_BUILD_PYTHON)
  add_subdirectory(apps/python)
endif()
