# UltraFace C++ Single-Image Demos

This directory contains two standalone C++ demos:

- `infer_ultraface_onnx.cpp`: run `version-slim-320_simplified.onnx` with ONNX Runtime
- `infer_ultraface_rknn.cpp`: run `version-slim-320_simplified.rknn` with RKNN API on device

Both demos share the same postprocessing in `ultraface_common.h`:

- RGB resize to `320x240`
- UltraFace priors
- box decode
- NMS
- optional label file loading

## 1. Host ONNX build and test

Build from repo root:

```bash
g++ -std=c++17 -O2 \
  modules/Face-Detector-1MB-master/example/infer_ultraface_onnx.cpp \
  -Ithird_party/onnxruntime-linux-x64-1.18.1/include \
  -Lthird_party/onnxruntime-linux-x64-1.18.1/lib -lonnxruntime \
  $(pkg-config --cflags --libs opencv4) \
  -Wl,-rpath,$PWD/third_party/onnxruntime-linux-x64-1.18.1/lib \
  -o /tmp/infer_ultraface_onnx
```

Single-image test:

```bash
/tmp/infer_ultraface_onnx \
  --model models/Face-Detector-1MB-master/version-slim-320_simplified.onnx \
  --image data/rgb/0205夜晚/ir_proc/000150.png \
  --save /tmp/ultraface_onnx_result.jpg \
  --threshold 0.3
```

Note:

- On the sample night image above, `--threshold 0.7` produced `0 face(s)`.
- Lowering to `--threshold 0.3` produced `1 face(s)` on local verification.

## 2. Board RKNN build and test

Build on the RKNN target board from repo root:

```bash
g++ -std=c++17 -O2 \
  modules/Face-Detector-1MB-master/example/infer_ultraface_rknn.cpp \
  -Ithird_party/librknn_api/include \
  -Lthird_party/librknn_api/aarch64 -lrknnrt \
  $(pkg-config --cflags --libs opencv4) \
  -Wl,-rpath,$PWD/third_party/librknn_api/aarch64 \
  -o /tmp/infer_ultraface_rknn
```

Single-image board test:

```bash
export LD_LIBRARY_PATH=$PWD/third_party/librknn_api/aarch64:$LD_LIBRARY_PATH
/tmp/infer_ultraface_rknn \
  --model models/Face-Detector-1MB-master/version-slim-320_simplified.rknn \
  --image data/rgb/0205夜晚/ir_proc/000150.png \
  --save /tmp/ultraface_rknn_result.jpg \
  --threshold 0.3 \
  --core-mask auto
```

Useful RKNN switches:

- `--input-format auto|nhwc|nchw`
- `--manual-normalize`
- `--core-mask auto|0|1|2|0_1|0_1_2|all`

## 3. Optional CMake targets

From repo root:

```bash
cmake -S . -B build_ultraface -DBUILD_ULTRAFACE_ONNX_EXAMPLE=ON
cmake --build build_ultraface --target ultraface_onnx_example -j4
```

On board:

```bash
cmake -S . -B build_ultraface_rknn \
  -DBUILD_ULTRAFACE_RKNN_EXAMPLE=ON \
  -DRKNN_ARCH=aarch64
cmake --build build_ultraface_rknn --target ultraface_rknn_example -j4
```
