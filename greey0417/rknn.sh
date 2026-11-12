#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${PROJECT_DIR}/build_rknn}"
RKNN_API_ROOT="${RKNN_API_ROOT:-${PROJECT_DIR}/third_party/librknn_api}"

CAMERA_ID="${CAMERA_ID:-73}"
CAMERA_PARAM_FILE="${CAMERA_PARAM_FILE:-${PROJECT_DIR}/cam_param.txt}"
UI_STATE_FILE="${UI_STATE_FILE:-${PROJECT_DIR}/ui_state.json}"
DEBUG_IMAGE_DIR="${DEBUG_IMAGE_DIR:-${PROJECT_DIR}/debug_out-rknn}"
SAVE_VIDEO="${SAVE_VIDEO:-}"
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

for cmake_build_dir in \
  "${PROJECT_DIR}/build" \
  "${PROJECT_DIR}/build_onnx" \
  "${PROJECT_DIR}/build_rknn" \
  "${BUILD_DIR}"; do
  reset_stale_cmake_build_dir "${cmake_build_dir}" "${PROJECT_DIR}"
done

cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" \
  -DBUILD_WITH_RKNN=ON \
  -DRKNN_API_ROOT="${RKNN_API_ROOT}" \
  -DRKNN_ARCH=aarch64 \
  -DCMAKE_CXX_FLAGS="-DDMS_LOG_LEVEL=3"

cmake --build "${BUILD_DIR}" --target person_pipeline_app -j4

cd "${PROJECT_DIR}"

cmd=(
  "${BUILD_DIR}/pipeline/person_pipeline_app"
  "models/FastestDet/new_data_passenger_AP05:0.776087.rknn"
  "models/mobilenetv3/belt/best_mobilenetv3_large_model_crop_mix_plus0413_b256_occfix.rknn"
  "models/rtmpose/rtmpose-s/rtmpose-m-fp32test.rknn"
  --camera "${CAMERA_ID}"
  --det-labels "modules/FastestDet/label.txt"
  --belt-labels "modules/mobilenetv3/label.txt"
  --babyseat-dir-model "models/mobilenetv3/babyseat-direction/best_mobilenetv3_small_model_babyseat_2class.rknn"
  --babyseat-dir-labels "models/mobilenetv3/babyseat-direction/2_classes.txt"
  --age-model "models/age-gender-split/best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_gray3_ordinal.rknn"
  --gender-model "models/age-gender-split/mobilenetv3_small_100_0324_gender_split_dataset_gray_3source_0325_random.rknn"
  --age-thr 0.5
  --gender-thr 0.7
  --age-labels "0-6,8-16,18-100"
  --gender-labels "female,male"
  --mono-model "modules/lite-mono/example/split_models/weights19_old/weights19_old_no_xca_encoder.rknn"
  --mono-depth-model "modules/lite-mono/example/split_models/weights19_old/weights19_old_no_xca_depth.rknn"
  --mono-calib "modules/lite-mono/auto_calib.yaml"
  --bodytype-model "${BODYTYPE_MODEL}"
  --bodytype-calib-driver
  --bodytype-calib-seat "${BODYTYPE_CALIB_SEAT}"
  --bodytype-calib-file "${BODYTYPE_CALIB_FILE}"
  --bodytype-calib-samples "${BODYTYPE_CALIB_SAMPLES}"
  --face-model "models/Face-Detector-1MB-master/version-slim-320_simplified.rknn"
  --ui-state-file "${UI_STATE_FILE}"
  --cls-crop-expand-ratio 0
  --age-gender-crop-expand-ratio 0
  --camera-fps 5
  --select-front-seat-roi
  --select-dashboard-roi
  --camera-param-file "${CAMERA_PARAM_FILE}"
  --camera-param-profile ir
  --save-debug-images "${DEBUG_IMAGE_DIR}"
)

if [[ -n "${SAVE_VIDEO}" ]]; then
  cmd+=(--save-video "${SAVE_VIDEO}")
fi

LITE_MONO_STABLE_MODE="${LITE_MONO_STABLE_MODE:-1}" \
LITE_MONO_RKNN_CORE_MASK="${LITE_MONO_RKNN_CORE_MASK:-0}" \
RTMPOSE_RKNN_CORE_MASK="${RTMPOSE_RKNN_CORE_MASK:-1}" \
DMS_RKNN_DISABLE_FACE_WORKER="${DMS_RKNN_DISABLE_FACE_WORKER:-1}" \
DMS_RKNN_DISABLE_FRONT_PARALLEL="${DMS_RKNN_DISABLE_FRONT_PARALLEL:-1}" \
DMS_RKNN_DISABLE_MONO_PARALLEL="${DMS_RKNN_DISABLE_MONO_PARALLEL:-1}" \
DMS_RKNN_WAIT_TIMEOUT_MS="${DMS_RKNN_WAIT_TIMEOUT_MS:-5000}" \
DMS_LOG_LEVEL="${DMS_LOG_LEVEL:-3}" \
"${cmd[@]}"

# UI can be started separately if needed:
# python3 -m http.server 8080 --directory "${PROJECT_DIR}"
# chromium --kiosk http://127.0.0.1:8080/ui_bentley_lexus.html
