cmake_minimum_required(VERSION 3.16)
project(DMS_OMS LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_CUDA "Link CUDA cudart (optional)" OFF)

# OpenCV
find_package(OpenCV REQUIRED)

# ONNX Runtime (vendor-only content under third_party/)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(ONNXRUNTIME_ROOT_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-x64-1.18.1")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(ONNXRUNTIME_ROOT_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-aarch64-1.18.1")
else()
    set(ONNXRUNTIME_ROOT_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-x64-1.18.1")
endif()

set(ONNXRUNTIME_ROOT_LEGACY_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-aarch64-1.18.1")
if(NOT DEFINED ONNXRUNTIME_ROOT OR ONNXRUNTIME_ROOT STREQUAL "" OR
   ONNXRUNTIME_ROOT STREQUAL ONNXRUNTIME_ROOT_LEGACY_DEFAULT)
    set(ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT_DEFAULT}" CACHE PATH "ONNX Runtime root" FORCE)
else()
    set(ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}" CACHE PATH "ONNX Runtime root")
endif()

if(DEFINED ONNXRUNTIME_INCLUDE_DIR AND
   NOT ONNXRUNTIME_INCLUDE_DIR MATCHES "^${ONNXRUNTIME_ROOT}(/|$)")
    unset(ONNXRUNTIME_INCLUDE_DIR CACHE)
endif()
if(DEFINED ONNXRUNTIME_LIB AND
   NOT ONNXRUNTIME_LIB MATCHES "^${ONNXRUNTIME_ROOT}(/|$)")
    unset(ONNXRUNTIME_LIB CACHE)
endif()

find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH)

if(NOT ONNXRUNTIME_LIB)
    file(GLOB ONNXRUNTIME_LIB_CANDIDATES
        "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so*"
        "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.dylib*"
        "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll")
    list(SORT ONNXRUNTIME_LIB_CANDIDATES COMPARE NATURAL ORDER DESCENDING)
    list(LENGTH ONNXRUNTIME_LIB_CANDIDATES ONNXRUNTIME_LIB_CANDIDATES_N)
    if(ONNXRUNTIME_LIB_CANDIDATES_N GREATER 0)
        list(GET ONNXRUNTIME_LIB_CANDIDATES 0 ONNXRUNTIME_LIB)
    endif()
endif()

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR
        "ONNXRuntime not found under ${ONNXRUNTIME_ROOT}. "
        "Expected include/onnxruntime_cxx_api.h and a library under lib/ "
        "(for example libonnxruntime.so or libonnxruntime.so.1.18.1).")
endif()

add_library(onnxruntime SHARED IMPORTED GLOBAL)
set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION "${ONNXRUNTIME_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")

# RTMPose/RTMDet ONNX wrapper packaged as a local module (sources moved out of third_party)
add_library(rtm_infer STATIC
    modules/rtmpose_onnx/src/rtmdetection.cpp
    modules/rtmpose_onnx/src/rtmpose.cpp
    modules/rtmpose_onnx/src/pose_depth.cpp
)
target_include_directories(rtm_infer
    PUBLIC
        modules/rtmpose_onnx/include
        ${ONNXRUNTIME_INCLUDE_DIR}
)
target_link_libraries(rtm_infer
    PUBLIC
        onnxruntime
        ${OpenCV_LIBS}
        pthread
        dl)

# Main demo
add_executable(dms_oms_demo apps/demo_pose_depth.cpp)
target_include_directories(dms_oms_demo PRIVATE modules/rtmpose_onnx/include)
target_link_libraries(dms_oms_demo PRIVATE rtm_infer)

# Optional: UltraFace ONNX demo
option(BUILD_ULTRAFACE_ONNX_EXAMPLE "Build UltraFace ONNX single-image example" OFF)
if(BUILD_ULTRAFACE_ONNX_EXAMPLE)
    add_executable(ultraface_onnx_example
        modules/Face-Detector-1MB-master/example/infer_ultraface_onnx.cpp)
    target_include_directories(ultraface_onnx_example PRIVATE
        modules/Face-Detector-1MB-master/example
        ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(ultraface_onnx_example PRIVATE
        onnxruntime
        ${OpenCV_LIBS}
        pthread
        dl)
endif()

# Optional: Shufflenet belt RKNN demo
option(BUILD_BELT_RKNN "Build belt RKNN inference example" OFF)
option(BUILD_ULTRAFACE_RKNN_EXAMPLE "Build UltraFace RKNN single-image example" OFF)
set(RKNN_API_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/librknn_api" CACHE PATH "Path where librknn_api was copied")
set(RKNN_ARCH "$ENV{RKNN_ARCH}" CACHE STRING "RKNN runtime arch (aarch64|armhf|armhf-uclibc|x86_64)")
if(NOT RKNN_ARCH)
    set(RKNN_ARCH "aarch64")
endif()

if(BUILD_BELT_RKNN AND EXISTS ${RKNN_API_ROOT})
    find_path(RKNN_INCLUDE_DIR rknn_api.h HINTS ${RKNN_API_ROOT}/include)
    find_library(RKNN_API_LIB NAMES rknnrt rknnmrt
        HINTS
            ${RKNN_API_ROOT}/${RKNN_ARCH}
            ${RKNN_API_ROOT}/${RKNN_ARCH}-uclibc
            ${RKNN_API_ROOT})

    if(RKNN_INCLUDE_DIR AND RKNN_API_LIB)
        add_library(belt_infer STATIC modules/Shufflenet_belt/src/infer_belt_rknn.cpp)
        target_include_directories(belt_infer
            PUBLIC modules/Shufflenet_belt/include ${RKNN_INCLUDE_DIR})
        target_link_libraries(belt_infer PUBLIC ${OpenCV_LIBS} ${RKNN_API_LIB})

        add_executable(belt_rknn_example modules/Shufflenet_belt/example/infer_belt_rknn_main.cpp)
        target_include_directories(belt_rknn_example PRIVATE modules/Shufflenet_belt/include)
        target_link_libraries(belt_rknn_example PRIVATE belt_infer)
    else()
        message(WARNING "librknn_api not found under ${RKNN_API_ROOT}. Skipping belt_rknn_example.")
    endif()
elseif(BUILD_BELT_RKNN)
    message(WARNING "BUILD_BELT_RKNN=ON but ${RKNN_API_ROOT} is missing.")
endif()

if(BUILD_ULTRAFACE_RKNN_EXAMPLE AND EXISTS ${RKNN_API_ROOT})
    if(NOT RKNN_INCLUDE_DIR)
        find_path(RKNN_INCLUDE_DIR rknn_api.h HINTS ${RKNN_API_ROOT}/include)
    endif()
    if(NOT RKNN_API_LIB)
        find_library(RKNN_API_LIB NAMES rknnrt rknnmrt
            HINTS
                ${RKNN_API_ROOT}/${RKNN_ARCH}
                ${RKNN_API_ROOT}/${RKNN_ARCH}-uclibc
                ${RKNN_API_ROOT})
    endif()

    if(RKNN_INCLUDE_DIR AND RKNN_API_LIB)
        add_executable(ultraface_rknn_example
            modules/Face-Detector-1MB-master/example/infer_ultraface_rknn.cpp)
        target_include_directories(ultraface_rknn_example PRIVATE
            modules/Face-Detector-1MB-master/example
            ${RKNN_INCLUDE_DIR})
        target_link_libraries(ultraface_rknn_example PRIVATE
            ${OpenCV_LIBS}
            ${RKNN_API_LIB})
    else()
        message(WARNING "librknn_api not found under ${RKNN_API_ROOT}. Skipping ultraface_rknn_example.")
    endif()
elseif(BUILD_ULTRAFACE_RKNN_EXAMPLE)
    message(WARNING "BUILD_ULTRAFACE_RKNN_EXAMPLE=ON but ${RKNN_API_ROOT} is missing.")
endif()

if(USE_CUDA)
    find_library(CUDART_LIB cudart HINTS /usr/local/cuda/lib64)
    if(CUDART_LIB)
        target_link_libraries(rtm_infer PUBLIC ${CUDART_LIB})
    endif()
endif()

target_compile_definitions(dms_oms_demo PRIVATE PROJECT_SOURCE_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\")

# Person analytics pipeline (FastestDet + belt cls + RTMPose + depth)
add_subdirectory(pipeline)
