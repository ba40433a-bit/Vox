cmake_minimum_required(VERSION 3.16)
project(ol_stt_trainer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Standalone HOST-ONLY build file for OL-owned offline STT training & provisioning.
# Does NOT modify Android Gradle, app/src/main/cpp/CMakeLists.txt, or CI workflows.
# Reuses existing OL C++17 audio, container, vocabulary, model, and decoder sources directly
# so feature extraction, binary layout, and CTC decoding stay 100% bit-exact.

get_filename_component(VOX_CPP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../app/src/main/cpp" ABSOLUTE)

add_library(ol_vox_core_host STATIC
    "${VOX_CPP_ROOT}/audio/VoxNoiseReducer.cpp"
    "${VOX_CPP_ROOT}/audio/VoxAcousticFrontend.cpp"
    "${VOX_CPP_ROOT}/stt/OlVocab.cpp"
    "${VOX_CPP_ROOT}/stt/OlModelLoader.cpp"
    "${VOX_CPP_ROOT}/stt/OlMathKernels.cpp"
    "${VOX_CPP_ROOT}/stt/OlGruCtcModel.cpp"
    "${VOX_CPP_ROOT}/stt/OlCtcDecoder.cpp"
    "${VOX_CPP_ROOT}/utils/VoxNativeLogger.cpp"
)

target_include_directories(ol_vox_core_host PUBLIC
    "${VOX_CPP_ROOT}/audio"
    "${VOX_CPP_ROOT}/stt"
    "${VOX_CPP_ROOT}/utils"
)

target_compile_options(ol_vox_core_host PRIVATE
    -Wall -Wextra -Wpedantic
)

add_library(ol_trainer_lib STATIC
    OlWavReader.cpp
    OlDatasetManifest.cpp
    OlModelExporter.cpp
    OlGruCtcTrainer.cpp
)

target_include_directories(ol_trainer_lib PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(ol_trainer_lib PUBLIC ol_vox_core_host)

target_compile_options(ol_trainer_lib PRIVATE
    -Wall -Wextra -Wpedantic
)

add_executable(ol_dataset_tool ol_dataset_tool_main.cpp)
target_link_libraries(ol_dataset_tool PRIVATE ol_trainer_lib)

add_executable(ol_stt_train ol_stt_train_main.cpp)
target_link_libraries(ol_stt_train PRIVATE ol_trainer_lib)

add_executable(ol_model_export ol_model_export_main.cpp)
target_link_libraries(ol_model_export PRIVATE ol_trainer_lib)
