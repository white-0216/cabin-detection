#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-mmdeploy310}"
LITE_MONO_REPO="${LITE_MONO_REPO:-/home/xdu/智能座舱项目/单目深度估计/Lite-Mono}"
WEIGHTS_DIR="${WEIGHTS_DIR:-${LITE_MONO_REPO}/tmp/lite-mono_old/models/weights_19}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/split_models/weights19_old}"
PREFIX="${PREFIX:-weights19_old}"
TARGET="${TARGET:-rk3576}"
EXPORT_WHICH="${EXPORT_WHICH:-both}"
BUILD_WHICH="${BUILD_WHICH:-both}"
DISABLE_XCA="${DISABLE_XCA:-0}"

mkdir -p "${OUT_DIR}"

EXPORT_ARGS=()
if [ "${DISABLE_XCA}" = "1" ]; then
  EXPORT_ARGS+=(--disable-xca)
fi

conda run -n "${ENV_NAME}" python "${SCRIPT_DIR}/export_lite_mono_split_onnx.py" \
  --lite-mono-repo "${LITE_MONO_REPO}" \
  --weights-folder "${WEIGHTS_DIR}" \
  --output-dir "${OUT_DIR}" \
  --export "${EXPORT_WHICH}" \
  --prefix "${PREFIX}" \
  "${EXPORT_ARGS[@]}"

conda run -n "${ENV_NAME}" python "${SCRIPT_DIR}/build_lite_mono_split_rknn.py" \
  --manifest "${OUT_DIR}/${PREFIX}_manifest.json" \
  --target "${TARGET}" \
  --build "${BUILD_WHICH}"

echo "[OK] Exported split models to ${OUT_DIR}"
