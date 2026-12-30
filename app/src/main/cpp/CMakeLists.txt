cmake_minimum_required(VERSION 3.22.1)

project("vox_native" LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(
    vox_native
    SHARED
    core/VoxEngine.cpp
    audio/VoxAudioBuffer.cpp
    audio/VoxAudioCapture.cpp
    audio/VoxNoiseReducer.cpp
    audio/VoxAcousticFrontend.cpp
    audio/VoxVoiceActivityDetector.cpp
    audio/VoxAudioProcessor.cpp
    wakeword/VoxWakeWordFeatures.cpp
    wakeword/VoxWakeWordTemplates.cpp
    wakeword/VoxWakeWordEngine.cpp
    stt/OlVocab.cpp
    stt/OlModelLoader.cpp
    stt/OlMathKernels.cpp
    stt/OlGruCtcModel.cpp
    stt/OlCtcDecoder.cpp
    stt/OlSttPipeline.cpp
    utils/VoxNativeLogger.cpp
    jni/VoxNativeBridge.cpp
)

target_include_directories(
    vox_native
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/core
    ${CMAKE_CURRENT_SOURCE_DIR}/audio
    ${CMAKE_CURRENT_SOURCE_DIR}/wakeword
    ${CMAKE_CURRENT_SOURCE_DIR}/stt
    ${CMAKE_CURRENT_SOURCE_DIR}/utils
)

target_compile_options(
    vox_native
    PRIVATE
    -Wall
    -Wextra
    -Werror=return-type
    -fvisibility=hidden
)

# Android 15/16+ 16 KB memory page-size compatibility.
target_link_options(
    vox_native
    PRIVATE
    "-Wl,-z,max-page-size=16384"
)

find_library(
    log-lib
    log
)

target_link_libraries(
    vox_native
    PRIVATE
    ${log-lib}
)

# Built-in offline multilingual speech runtime (whisper.cpp v1.9.6, MIT License).
# Isolated in libvox_whisper.so so libvox_native.so exports remain completely unchanged.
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

add_subdirectory(
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/whisper_cpp
    ${CMAKE_CURRENT_BINARY_DIR}/whisper_cpp_build
    EXCLUDE_FROM_ALL
)

add_library(
    vox_whisper
    SHARED
    jni/VoxWhisperBridge.cpp
)

target_include_directories(
    vox_whisper
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/whisper_cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/whisper_cpp/ggml/include
)

target_compile_options(
    vox_whisper
    PRIVATE
    -Wall
    -Wextra
    -Werror=return-type
    -fvisibility=hidden
)

# Android 15/16+ 16 KB memory page-size compatibility.
target_link_options(
    vox_whisper
    PRIVATE
    "-Wl,-z,max-page-size=16384"
)

target_link_libraries(
    vox_whisper
    PRIVATE
    whisper
    ${log-lib}
)

