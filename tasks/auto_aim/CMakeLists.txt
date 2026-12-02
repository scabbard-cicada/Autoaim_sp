cmake_minimum_required(VERSION 3.16)

if(NOT OpenVINO_DIR)
    if(EXISTS "/opt/intel/openvino_2025/runtime/cmake")
        set(OpenVINO_DIR "/opt/intel/openvino_2025/runtime/cmake")
    elseif(EXISTS "/opt/intel/openvino_2024.6.0/runtime/cmake")
        set(OpenVINO_DIR "/opt/intel/openvino_2024.6.0/runtime/cmake")
    endif()
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS /usr/include /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu)
find_library(TENSORRT_LIBRARY nvinfer
    HINTS /usr/lib /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu)
find_path(CUDA_INCLUDE_DIR cuda_runtime_api.h
    HINTS /usr/local/cuda/include /usr/include)
find_library(CUDA_RUNTIME_LIBRARY cudart
    HINTS /usr/local/cuda/lib64 /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu)

add_subdirectory(planner/tinympc)

set(AUTO_AIM_SOURCES
    armor.cpp
    classifier.cpp 
    detector.cpp
    solver.cpp
    aimer.cpp
    target.cpp
    tracker.cpp
    voter.cpp
    shooter.cpp
    yolo.cpp
    planner/planner.cpp
)

if(TENSORRT_INCLUDE_DIR AND TENSORRT_LIBRARY AND CUDA_INCLUDE_DIR AND CUDA_RUNTIME_LIBRARY AND CMAKE_CUDA_COMPILER)
    message(STATUS "TensorRT + CUDA found: ${TENSORRT_LIBRARY} (enabling YOLOTRT + CUDA preprocess)")
    list(APPEND AUTO_AIM_SOURCES yolos/yolo_trt.cpp yolos/yolo_trt_preprocess.cu)
endif()

add_library(auto_aim OBJECT ${AUTO_AIM_SOURCES})

target_link_libraries(auto_aim io openvino::runtime tinympcstatic)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    target_compile_options(auto_aim PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=armv8.2-a+fp16>)
endif()

if(TENSORRT_INCLUDE_DIR AND TENSORRT_LIBRARY AND CUDA_INCLUDE_DIR AND CUDA_RUNTIME_LIBRARY AND CMAKE_CUDA_COMPILER)
    target_compile_definitions(auto_aim PUBLIC USE_TENSORRT)
    target_include_directories(auto_aim PUBLIC ${TENSORRT_INCLUDE_DIR} ${CUDA_INCLUDE_DIR})
    target_compile_options(auto_aim PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
    target_link_libraries(auto_aim ${TENSORRT_LIBRARY} ${CUDA_RUNTIME_LIBRARY})
endif()