cmake_minimum_required(VERSION 3.22.1)
project(vox_whisper_ndk_eval LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(WHISPER_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(WHISPER_SDL2 OFF CACHE BOOL "" FORCE)
set(WHISPER_CURL OFF CACHE BOOL "" FORCE)
set(WHISPER_COREML OFF CACHE BOOL "" FORCE)
set(WHISPER_OPENVINO OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_HIP OFF CACHE BOOL "" FORCE)
set(GGML_SYCL OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL OFF CACHE BOOL "" FORCE)
set(GGML_RPC OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

get_filename_component(VOX_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(WHISPER_CPP_DIR "${VOX_REPO_ROOT}/app/src/main/cpp/third_party/whisper_cpp")

add_subdirectory(
    "${WHISPER_CPP_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/whisper_cpp_build"
    EXCLUDE_FROM_ALL
)

add_executable(vox_whisper_ndk_eval vox_whisper_ndk_eval.cpp)
target_include_directories(
    vox_whisper_ndk_eval
    PRIVATE
    "${WHISPER_CPP_DIR}/include"
    "${WHISPER_CPP_DIR}/ggml/include"
)

option(VOX_STATIC_NDK_EVAL "Link statically for direct x86_64 NDK binary execution" OFF)
if(VOX_STATIC_NDK_EVAL)
    target_link_options(vox_whisper_ndk_eval PRIVATE -static)
endif()

target_link_libraries(vox_whisper_ndk_eval PRIVATE whisper m)
