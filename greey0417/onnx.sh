#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${PROJECT_DIR}/build_onnx}"
ONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-${PROJECT_DIR}/third_party/onnxruntime-linux-x64-1.18.1}"

CAMERA_ID="${CAMERA_ID:-0}"
CAMERA_PARAM_FILE="${CAMERA_PARAM_FILE:-${PROJECT_DIR}/cam_param.txt}"
UI_STATE_FILE="${UI_STATE_FILE:-${PROJECT_DIR}/ui_state.json}"
DEBUG_IMAGE_DIR="${DEBUG_IMAGE_DIR:-${PROJECT_DIR}/debug_out-03262}"
SAVE_VIDEO="${SAVE_VIDEO:-${PROJECT_DIR}/out_onnx.mp4}"
BODYTYPE_MODEL="${BODYTYPE_MODEL:-${PROJECT_DIR}/models/bodytype/bodytype_cluster_model.yml}"
BODYTYPE_CALIB_FILE="${BODYTYPE_CALIB_FILE:-${PROJECT_DIR}/models/bodytype/bodytype_runtime_coordinate_calib.yml}"
BODYTYPE_CALIB_SAMPLES="${BODYTYPE_CALIB_SAMPLES:-30}"
BODYTYPE_CALIB_SEAT="${BODYTYPE_CALIB_SEAT:-front_left}"

reset_stale_cmake_build_dir() {
  local build_dir="$1"
  local project_dir="$2"
  local cache_file="${build_dir}/CMakeCache.txt"
  if [[ ! -f "${cache_file}" ]]; then
    return
  fi

  local cached_source=""
  cached_source="$(grep -E '^CMAKE_HOME_DIRECTORY:INTERNAL=' "${cache_file}" | cut -d= -f2- || true)"
  if [[ -n "${cached_source}" && "${cached_source}" != "${project_dir}" ]]; then
    local stale_dir="${build_dir}.stale_$(date +%Y%m%d_%H%M%S)"
    echo "[build] stale CMake cache: ${cached_source} -> ${project_dir}; moving ${build_dir} to ${stale_dir}"
    mv "${build_dir}" "${stale_dir}"
  fi
}

export LD_LIBRARY_PATH="${ONNXRUNTIME_ROOT}/lib:${LD_LIBRARY_PATH:-}"

for cmake_build_dir in \
  "${PROJECT_DIR}/build" \
  "${PROJECT_DIR}/build_onnx" \
  "${PROJECT_DIR}/build_rknn" \
  "${BUILD_DIR}"; do
  reset_stale_cmake_build_dir "${cmake_build_dir}" "${PROJECT_DIR}"
done

cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" \
  -DONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT}" \
  -DCMAKE_CXX_FLAGS="-DDMS_LOG_LEVEL=3"

cmake --build "${BUILD_DIR}" --target person_pipeline_app -j4

cd "${PROJECT_DIR}"

DMS_LOG_LEVEL="${DMS_LOG_LEVEL:-3}" \
"${BUILD_DIR}/pipeline/person_pipeline_app" \
  "models/FastestDet/babyseat-ap05-0.6751-352x352.onnx" \
  "models/mobilenetv3/belt/mobilenetv3_large_model_exclude_belt2_leftheyellow.onnx" \
  "models/rtmpose/rtmpose-s/end2end.onnx" \
  --camera "${CAMERA_ID}" \
  --det-labels "modules/FastestDet/label.txt" \
  --belt-labels "modules/mobilenetv3/label.txt" \
  --babyseat-dir-model "models/mobilenetv3/babyseat-direction/best_mobilenetv3_small_model_babyseat_2class.onnx" \
  --babyseat-dir-labels "models/mobilenetv3/babyseat-direction/2_classes.txt" \
  --age-model "models/age-gender-split/best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_gray3_ordinal.onnx" \
  --gender-model "models/age-gender-split/mobilenetv3_small_100_0324_gender_split_dataset_gray_3source_0325_random.onnx" \
  --age-thr 0.5 \
  --gender-thr 0.7 \
  --age-labels "0-6,8-16,18-100" \
  --gender-labels "female,male" \
  --mono-model "models/lite-mono/lite_mono_full_2.5m.onnx" \
  --mono-calib "modules/lite-mono/auto_calib.yaml" \
  --bodytype-model "${BODYTYPE_MODEL}" \
  --bodytype-calib-driver \
  --bodytype-calib-seat "${BODYTYPE_CALIB_SEAT}" \
  --bodytype-calib-file "${BODYTYPE_CALIB_FILE}" \
  --bodytype-calib-samples "${BODYTYPE_CALIB_SAMPLES}" \
  --face-model "models/Face-Detector-1MB-master/version-slim-320_simplified.onnx" \
  --ui-state-file "${UI_STATE_FILE}" \
  --cls-crop-expand-ratio 0 \
  --age-gender-crop-expand-ratio 0 \
  --camera-fps 5 \
  --select-front-seat-roi \
  --select-dashboard-roi \
  --camera-param-file "${CAMERA_PARAM_FILE}" \
  --camera-param-profile ir \
  --save-debug-images "${DEBUG_IMAGE_DIR}" \
  --save-video "${SAVE_VIDEO}"

# UI can be started separately if needed:
# python3 -m http.server 8080 --directory "${PROJECT_DIR}"
# chromium --kiosk http://127.0.0.1:8080/ui.html
