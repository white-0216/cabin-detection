#!/bin/sh
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
runtime=${ONNXRUNTIME_ROOT:-"$base/greey0417/third_party/onnxruntime-linux-aarch64-1.18.1"}
cmake -S "$base/greey0417" -B "$base/build_pi_release" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_RKNN=OFF -DUSE_CUDA=OFF \
  -DBUILD_HEIGHT_PARAM_COLLECTOR=OFF -DONNXRUNTIME_ROOT="$runtime"
cmake --build "$base/build_pi_release" --target person_pipeline_app -j "${BUILD_JOBS:-4}"
