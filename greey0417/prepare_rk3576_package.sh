#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_NAME="$(basename "${PROJECT_DIR}")"
OUT_DIR="${OUT_DIR:-$(dirname "${PROJECT_DIR}")}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_FILE="${OUT_FILE:-${OUT_DIR}/${PROJECT_NAME}_rk3576_${STAMP}.tar.gz}"

required_paths=(
  "CMakeLists.txt"
  "rknn.sh"
  "cam_param.txt"
  "third_party/librknn_api/aarch64/librknnrt.so"
  "models/FastestDet/new_data_passenger_AP05:0.776087.rknn"
  "models/mobilenetv3/belt/best_mobilenetv3_large_model_crop_mix_plus0413_b256_occfix.rknn"
  "models/rtmpose/rtmpose-s/rtmpose-m-fp32test.rknn"
  "modules/lite-mono/example/split_models/weights19_old/weights19_old_no_xca_encoder.rknn"
  "modules/lite-mono/example/split_models/weights19_old/weights19_old_no_xca_depth.rknn"
  "models/bodytype/bodytype_cluster_model.yml"
)

missing=0
for rel in "${required_paths[@]}"; do
  if [[ ! -e "${PROJECT_DIR}/${rel}" ]]; then
    echo "[package] missing required path: ${rel}" >&2
    missing=1
  fi
done
if [[ "${missing}" != "0" ]]; then
  exit 1
fi

mkdir -p "${OUT_DIR}"

echo "[package] project: ${PROJECT_DIR}"
echo "[package] output:  ${OUT_FILE}"
echo "[package] excluding generated build/cache/debug/video files"

tar -C "$(dirname "${PROJECT_DIR}")" \
  --exclude="${PROJECT_NAME}/build" \
  --exclude="${PROJECT_NAME}/build_*" \
  --exclude="${PROJECT_NAME}/build.*" \
  --exclude="${PROJECT_NAME}/*.stale_*" \
  --exclude="${PROJECT_NAME}/debug_out*" \
  --exclude="${PROJECT_NAME}/dual_camera_compare_out" \
  --exclude="${PROJECT_NAME}/height_collect_out" \
  --exclude="${PROJECT_NAME}/out_*.mp4" \
  --exclude="${PROJECT_NAME}/pipeline_out.jpg" \
  --exclude="${PROJECT_NAME}/ui_state.json" \
  --exclude="${PROJECT_NAME}/bodytype_runtime_log.csv" \
  -czf "${OUT_FILE}" \
  "${PROJECT_NAME}"

echo "[package] done"
echo "[package] copy to RK3576, then run:"
echo "  tar -xzf $(basename "${OUT_FILE}")"
echo "  cd ${PROJECT_NAME}"
echo "  ./rknn.sh"
