cmake_minimum_required(VERSION 3.16.3)

project(sp_vision)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)
message(STATUS "--------------------CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}--------------------")

include(CheckLanguage)
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 87)
endif()
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
endif()

find_package(OpenCV REQUIRED)
find_package(fmt REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(spdlog REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(nlohmann_json REQUIRED)
if(NOT OpenVINO_DIR)
    if(EXISTS "/opt/intel/openvino_2025/runtime/cmake")
        set(OpenVINO_DIR "/opt/intel/openvino_2025/runtime/cmake")
    elseif(EXISTS "/opt/intel/openvino_2024.6.0/runtime/cmake")
        set(OpenVINO_DIR "/opt/intel/openvino_2024.6.0/runtime/cmake")
    endif()
endif()
find_package(OpenVINO QUIET)

include_directories(${EIGEN3_INCLUDE_DIR})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR})


add_subdirectory(tools)
add_subdirectory(io)

##################calibration################
add_executable(capture calibration/capture.cpp)
add_executable(calibrate_camera calibration/calibrate_camera.cpp)
add_executable(calibrate_handeye calibration/calibrate_handeye.cpp)
add_executable(calibrate_robotworld_handeye calibration/calibrate_robotworld_handeye.cpp)
add_executable(split_video calibration/split_video.cpp)

target_link_libraries(capture ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io)
target_link_libraries(calibrate_camera ${OpenCV_LIBS} fmt::fmt yaml-cpp tools)
target_link_libraries(calibrate_handeye ${OpenCV_LIBS} fmt::fmt yaml-cpp tools)
target_link_libraries(calibrate_robotworld_handeye ${OpenCV_LIBS} fmt::fmt yaml-cpp tools)
target_link_libraries(split_video ${OpenCV_LIBS} fmt::fmt tools)

##################hardware/io tests##################
add_executable(camera_test tests/camera_test.cpp)
add_executable(hikrobot_compat_test tests/hikrobot_compat_test.cpp)
add_executable(protocol_c1c2_test tests/protocol_c1c2_test.cpp)
add_executable(gimbal_c1c2_test tests/gimbal_c1c2_test.cpp)

target_link_libraries(camera_test ${OpenCV_LIBS} fmt::fmt tools io)
target_link_libraries(hikrobot_compat_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io)
target_link_libraries(protocol_c1c2_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io)
target_link_libraries(gimbal_c1c2_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io)

if(OpenVINO_FOUND)
    add_subdirectory(tasks/auto_aim)
    add_subdirectory(tasks/auto_buff)

    ####################src###################
    add_executable(standard_mpc src/standard_mpc.cpp)
    add_executable(auto_aim_debug_mpc src/auto_aim_debug_mpc.cpp)

    target_link_libraries(standard_mpc ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim auto_buff tools io)
    target_link_libraries(auto_aim_debug_mpc ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim auto_buff tools io)

    ##################auto_aim tests##################
    add_executable(auto_aim_test tests/auto_aim_test.cpp)
    add_executable(camera_detect_test tests/camera_detect_test.cpp)
    add_executable(detector_video_test tests/detector_video_test.cpp)
    add_executable(gimbal_test tests/gimbal_test.cpp)
    add_executable(planner_test tests/planner_test.cpp)
    add_executable(planner_test_offline tests/planner_test_offline.cpp)

    target_link_libraries(auto_aim_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools io auto_aim)
    target_link_libraries(camera_detect_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools auto_aim io)
    target_link_libraries(detector_video_test ${OpenCV_LIBS} fmt::fmt yaml-cpp tools auto_aim)
    target_link_libraries(gimbal_test ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim tools io)
    target_link_libraries(planner_test ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim tools io)
    target_link_libraries(planner_test_offline ${OpenCV_LIBS} fmt::fmt yaml-cpp auto_aim tools io)
else()
    message(WARNING "OpenVINO not found; building tools/io, calibration, and hardware tests only.")
endif()
