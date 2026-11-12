option(BUILD_WITH_RKNN "Enable RKNN FastestDet path" OFF)

set(PERSON_PIPELINE_COMMON
    ${PROJECT_SOURCE_DIR}/pipeline/src/main.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/ir_to_bgr.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/mono_calib.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/camera_param_io.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/pose_angle.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/config_env.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/seat_filter.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/face_align.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/behavior_eval.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/metric_smooth.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/height_estimate.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/bodytype_classify.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/visualization.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/ui_state.cpp
    ${PROJECT_SOURCE_DIR}/modules/age-gender/src/infer_age_gender_onnx.cpp
    ${PROJECT_SOURCE_DIR}/modules/Face-Detector-1MB-master/src/infer_ultraface_onnx.cpp
    ${PROJECT_SOURCE_DIR}/modules/mtcnn-master/src/infer_mtcnn_onnx.cpp
    ${PROJECT_SOURCE_DIR}/modules/lite-mono/src/infer_lite_mono_onnx.cpp
    ${PROJECT_SOURCE_DIR}/modules/mobilenetv3/src/infer_mobilenetv3_onnx.cpp)
set(PERSON_PIPELINE_DET_ONNX ${PROJECT_SOURCE_DIR}/modules/FastestDet/src/infer_fastestdet_onnx.cpp)

set(PERSON_PIPELINE_SOURCE ${PROJECT_SOURCE_DIR}/pipeline/src/person_pipeline_onnx.cpp)

set(PERSON_PIPELINE_HAS_RKNN FALSE)
if(BUILD_WITH_RKNN)
    find_path(RKNN_INCLUDE_DIR rknn_api.h HINTS ${RKNN_API_ROOT}/include)
    find_library(RKNN_API_LIB NAMES rknnrt rknnmrt
        HINTS
            ${RKNN_API_ROOT}/${RKNN_ARCH}
            ${RKNN_API_ROOT}/${RKNN_ARCH}-uclibc
            ${RKNN_API_ROOT})
    if(RKNN_INCLUDE_DIR AND RKNN_API_LIB)
        add_library(rtmpose_rknn STATIC
            ${PROJECT_SOURCE_DIR}/modules/rtmpose_onnx/src/rtmpose_rknn_lib.cpp)
        target_include_directories(rtmpose_rknn
            PUBLIC
                ${PROJECT_SOURCE_DIR}/modules/rtmpose_onnx/include
                ${PROJECT_SOURCE_DIR}/modules/common
                ${RKNN_INCLUDE_DIR}
                ${OpenCV_INCLUDE_DIRS})
        target_link_libraries(rtmpose_rknn
            PUBLIC
                ${OpenCV_LIBS}
                ${RKNN_API_LIB})

        list(APPEND PERSON_PIPELINE_COMMON
            ${PROJECT_SOURCE_DIR}/modules/age-gender/src/infer_age_gender_rknn.cpp
            ${PROJECT_SOURCE_DIR}/modules/FastestDet/src/infer_fastestdet_rknn.cpp
            ${PROJECT_SOURCE_DIR}/modules/Face-Detector-1MB-master/src/infer_ultraface_rknn.cpp
            ${PROJECT_SOURCE_DIR}/modules/mtcnn-master/src/infer_mtcnn_rknn.cpp
            ${PROJECT_SOURCE_DIR}/modules/lite-mono/src/infer_lite_mono_rknn.cpp
            ${PROJECT_SOURCE_DIR}/modules/mobilenetv3/src/infer_mobilenetv3_rknn.cpp)
        set(PERSON_PIPELINE_SOURCE ${PROJECT_SOURCE_DIR}/pipeline/src/person_pipeline_rknn.cpp)
        set(PERSON_PIPELINE_HAS_RKNN TRUE)
    else()
        message(WARNING "RKNN runtime not found; building ONNX-only pipeline. Set RKNN_API_ROOT/RKNN_ARCH to enable.")
    endif()
endif()

if(NOT PERSON_PIPELINE_HAS_RKNN)
    list(APPEND PERSON_PIPELINE_COMMON ${PERSON_PIPELINE_DET_ONNX})
endif()

add_library(person_pipeline STATIC ${PERSON_PIPELINE_SOURCE} ${PERSON_PIPELINE_COMMON})
target_include_directories(person_pipeline
    PUBLIC
        ${PROJECT_SOURCE_DIR}/pipeline/include
        ${PROJECT_SOURCE_DIR}/modules/common
        ${PROJECT_SOURCE_DIR}/modules/age-gender/include
        ${PROJECT_SOURCE_DIR}/modules/Face-Detector-1MB-master/include
        ${PROJECT_SOURCE_DIR}/modules/mtcnn-master/include
        ${PROJECT_SOURCE_DIR}/modules/FastestDet/include
        ${PROJECT_SOURCE_DIR}/modules/lite-mono/include
        ${PROJECT_SOURCE_DIR}/modules/mobilenetv3/include
        ${PROJECT_SOURCE_DIR}/modules/rtmpose_onnx/include)
target_link_libraries(person_pipeline
    PUBLIC
        rtm_infer
        onnxruntime
        ${OpenCV_LIBS}
        pthread
        dl)

if(PERSON_PIPELINE_HAS_RKNN)
    target_compile_definitions(person_pipeline PUBLIC PERSON_PIPELINE_HAS_RKNN=1)
    target_include_directories(person_pipeline PUBLIC ${RKNN_INCLUDE_DIR})
    target_link_libraries(person_pipeline PUBLIC rtmpose_rknn ${RKNN_API_LIB})
else()
    target_compile_definitions(person_pipeline PUBLIC PERSON_PIPELINE_HAS_RKNN=0)
endif()

add_executable(person_pipeline_app ${PROJECT_SOURCE_DIR}/pipeline/src/main.cpp)
target_link_libraries(person_pipeline_app PRIVATE person_pipeline)
target_include_directories(person_pipeline_app PRIVATE ${PROJECT_SOURCE_DIR}/modules/common)

add_executable(bodytype_classify_test
    ${PROJECT_SOURCE_DIR}/pipeline/tests/bodytype_classify_test.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/bodytype_classify.cpp)
target_include_directories(bodytype_classify_test PRIVATE
    ${PROJECT_SOURCE_DIR}/pipeline/include
    ${PROJECT_SOURCE_DIR}/modules/common)
target_link_libraries(bodytype_classify_test PRIVATE ${OpenCV_LIBS})

add_executable(lite_mono_calib_app
    ${PROJECT_SOURCE_DIR}/pipeline/src/lite_mono_calib_app.cpp
    ${PROJECT_SOURCE_DIR}/pipeline/src/mono_calib.cpp
    ${PROJECT_SOURCE_DIR}/modules/lite-mono/src/infer_lite_mono_onnx.cpp)
target_include_directories(lite_mono_calib_app PRIVATE
    ${PROJECT_SOURCE_DIR}/pipeline/include
    ${PROJECT_SOURCE_DIR}/modules/lite-mono/include)
target_link_libraries(lite_mono_calib_app PRIVATE
    onnxruntime
    ${OpenCV_LIBS}
    pthread
    dl)

option(BUILD_HEIGHT_PARAM_COLLECTOR "Build realtime height parameter collector (Orbbec IR+Depth)" ON)
if(BUILD_HEIGHT_PARAM_COLLECTOR)
    set(HAS_ORBBEC_SDK FALSE)
    find_package(OrbbecSDK QUIET)
    if(OrbbecSDK_FOUND)
        set(HAS_ORBBEC_SDK TRUE)
    else()
        # Fallback layout: allow explicit root and support version-suffixed shared libs.
        set(ORBBEC_SDK_ROOT "" CACHE PATH "Orbbec SDK root containing include/libobsensor and lib dirs")
        if(NOT ORBBEC_SDK_ROOT AND DEFINED ENV{ORBBEC_SDK_ROOT})
            set(ORBBEC_SDK_ROOT "$ENV{ORBBEC_SDK_ROOT}")
        endif()
        if(NOT ORBBEC_SDK_ROOT AND DEFINED ENV{ORBBECSDK_ROOT})
            set(ORBBEC_SDK_ROOT "$ENV{ORBBECSDK_ROOT}")
        endif()
        if(NOT ORBBEC_SDK_ROOT)
            set(ORBBEC_SDK_ROOT "${PROJECT_SOURCE_DIR}")
        endif()

        set(OB_SDK_INCLUDE_DIR "${ORBBEC_SDK_ROOT}/include")
        if(EXISTS "${OB_SDK_INCLUDE_DIR}/libobsensor/ObSensor.hpp")
            find_library(OB_SDK_LIB
                NAMES OrbbecSDK
                PATHS
                    "${ORBBEC_SDK_ROOT}/build/linux_x86_64/lib"
                    "${ORBBEC_SDK_ROOT}/lib/x64"
                    "${ORBBEC_SDK_ROOT}/lib"
                NO_DEFAULT_PATH)
            if(NOT OB_SDK_LIB)
                file(GLOB OB_SDK_VER_LIBS
                    "${ORBBEC_SDK_ROOT}/build/linux_x86_64/lib/libOrbbecSDK.so*"
                    "${ORBBEC_SDK_ROOT}/lib/x64/libOrbbecSDK.so*"
                    "${ORBBEC_SDK_ROOT}/lib/libOrbbecSDK.so*")
                list(LENGTH OB_SDK_VER_LIBS OB_SDK_VER_LIBS_N)
                if(OB_SDK_VER_LIBS_N GREATER 0)
                    list(GET OB_SDK_VER_LIBS 0 OB_SDK_LIB)
                endif()
            endif()
            if(OB_SDK_LIB)
                set(HAS_ORBBEC_SDK TRUE)
                get_filename_component(OB_SDK_LIB_DIR "${OB_SDK_LIB}" DIRECTORY)
            endif()
        endif()
    endif()

    if(HAS_ORBBEC_SDK)
        add_executable(height_param_collector_app
            ${PROJECT_SOURCE_DIR}/pipeline/src/height_param_collector.cpp)
        target_link_libraries(height_param_collector_app PRIVATE person_pipeline)
        target_include_directories(height_param_collector_app PRIVATE ${PROJECT_SOURCE_DIR}/modules/common)

        if(OrbbecSDK_FOUND)
            target_link_libraries(height_param_collector_app PRIVATE ob::OrbbecSDK)
        else()
            find_package(Threads REQUIRED)
            target_include_directories(height_param_collector_app PRIVATE "${OB_SDK_INCLUDE_DIR}")
            target_link_libraries(height_param_collector_app PRIVATE "${OB_SDK_LIB}" Threads::Threads)
            set_target_properties(height_param_collector_app PROPERTIES BUILD_RPATH "${OB_SDK_LIB_DIR}")
            message(STATUS "height_param_collector_app using OrbbecSDK fallback: ${OB_SDK_LIB}")
        endif()
    else()
        message(WARNING "OrbbecSDK not found, skip building height_param_collector_app. "
                        "Try -DORBBEC_SDK_ROOT=/path/to/OrbbecSDK")
    endif()
endif()
