cmake_minimum_required(VERSION 3.16)
project(RTMPOSE_ONNX LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(USE_CUDA "Enable CUDA (append CUDA EP if available)" OFF)
option(BUILD_EXAMPLES "Build standalone examples in this module" ON)

# OpenCV
find_package(OpenCV REQUIRED)

# ONNX Runtime path (default matches repo layout)
set(ONNXRUNTIME_ROOT_PATH "${CMAKE_CURRENT_LIST_DIR}/../../third_party/onnxruntime-linux-x64-1.18.1"
    CACHE PATH "Path to unpacked onnxruntime-linux-x64-1.18.1")
find_path(ONNXRUNTIME_INCLUDE_DIRS onnxruntime_cxx_api.h
    PATHS "${ONNXRUNTIME_ROOT_PATH}/include" NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    PATHS "${ONNXRUNTIME_ROOT_PATH}/lib" NO_DEFAULT_PATH)

if(NOT ONNXRUNTIME_INCLUDE_DIRS OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "ONNX Runtime not found. Set ONNXRUNTIME_ROOT_PATH to your ORT unpack directory.")
endif()

add_library(rtm_infer STATIC
    src/rtmdetection.cpp
    src/rtmpose.cpp
)
target_include_directories(rtm_infer
    PUBLIC
        include
        ${ONNXRUNTIME_INCLUDE_DIRS}
        ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(rtm_infer
    PUBLIC
        ${ONNXRUNTIME_LIB}
        ${OpenCV_LIBS}
        pthread
        dl
)

if(USE_CUDA)
    find_library(CUDART_LIB cudart HINTS /usr/local/cuda/lib64)
    if(CUDART_LIB)
        target_link_libraries(rtm_infer PUBLIC ${CUDART_LIB})
        target_include_directories(rtm_infer PUBLIC /usr/local/cuda/include)
    else()
        message(WARNING "USE_CUDA=ON but cudart not found; continuing without CUDA.")
    endif()
endif()

set(RTMPOSE_MODEL_DIR "${CMAKE_CURRENT_LIST_DIR}/../models/rtmpose"
    CACHE PATH "Path to rtmpose/rtmdet model directory")
set(RTMPOSE_DATA_DIR "${CMAKE_CURRENT_LIST_DIR}/../data"
    CACHE PATH "Path to demo input data directory (ir/depth)")
set(RTMPOSE_OUTPUT_DIR "${CMAKE_CURRENT_LIST_DIR}/../outputs"
    CACHE PATH "Path to demo output directory")

if(BUILD_EXAMPLES)
    add_executable(rtm_demo
        examples/main.cpp
    )
    target_link_libraries(rtm_demo PRIVATE rtm_infer)
    target_compile_definitions(rtm_demo PRIVATE
        MODEL_DIR=\"${RTMPOSE_MODEL_DIR}\"
        DATA_DIR=\"${RTMPOSE_DATA_DIR}\"
        OUTPUT_DIR=\"${RTMPOSE_OUTPUT_DIR}\")

    # Optional: Orbbec live demo
    set(ORBBEC_SDK_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
    find_library(ORBBEC_LIB
        NAMES OrbbecSDK
        PATHS
            ${ORBBEC_SDK_ROOT}/build
            ${ORBBEC_SDK_ROOT}/build/lib
            ${ORBBEC_SDK_ROOT}/lib
            ${ORBBEC_SDK_ROOT}/lib/linux_x86_64
        NO_DEFAULT_PATH)

    if(ORBBEC_LIB)
        add_executable(rtm_demo_orbbec examples/main_orbbec.cpp)
        target_link_libraries(rtm_demo_orbbec PRIVATE rtm_infer ${ORBBEC_LIB})
        target_include_directories(rtm_demo_orbbec PRIVATE ${ORBBEC_SDK_ROOT}/include)
        target_compile_definitions(rtm_demo_orbbec PRIVATE
            MODEL_DIR=\"${RTMPOSE_MODEL_DIR}\"
            DATA_DIR=\"${RTMPOSE_DATA_DIR}\"
            OUTPUT_DIR=\"${RTMPOSE_OUTPUT_DIR}\")
    else()
        message(STATUS "OrbbecSDK not found; skipping 'rtm_demo_orbbec'.")
    endif()
endif()
