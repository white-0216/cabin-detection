# Camera Parameter Reference

## cam_param.txt

Source: [cam_param.txt](/home/xdu/智能座舱项目/DMS_OMS/greey0417/cam_param.txt)

This file contains two fisheye profiles with `640x480` calibration size and `4` distortion coefficients.

### RGB profile

- Resolution: `640 x 480`
- Camera matrix:

```text
[252.583621, 0.809496, 319.294847]
[0.000000, 251.973131, 239.523615]
[0.000000, 0.000000, 1.000000]
```

- Distortion: `[0.709659, -19.082635, 95.478857, -46.884447]`

### IR profile

- Resolution: `640 x 480`
- Camera matrix:

```text
[268.383241, 1.375168, 319.126823]
[0.000000, 267.944768, 239.319261]
[0.000000, 0.000000, 1.000000]
```

- Distortion: `[-0.597170, 7.186561, 29.379376, -105.333488]`

## Project Default CameraParam

Source: [pose_depth.h](/home/xdu/智能座舱项目/DMS_OMS/greey0417/modules/rtmpose_onnx/include/pose_depth.h:7)

This is the legacy built-in calibration used when `--camera-param-file` is not provided.

- Model: `pinhole / Brown-Conrady`
- Resolution: `1024 x 1024`
- Camera matrix:

```text
[505.163, 0.0, 520.519]
[0.0, 505.077, 521.047]
[0.0, 0.0, 1.0]
```

- Distortion: `[19.5157, 12.6314, 0.619415, 19.7907, 19.2669, 3.34924, 7.62024e-05, 7.50787e-06]`
- Depth scale: `1.0 mm/raw`

## Current Code Path

- `--camera-param-file <path> --camera-param-profile ir` loads `cam_param.txt`-style fisheye intrinsics for IR input.
- `--camera-param-file <path> --camera-param-profile rgb` loads the RGB profile for color-aligned input.
- If no file is passed, the project keeps using the legacy built-in pinhole parameters.
- `keypointsTo3D()` and the collector point-cloud/back-projection path now support both models. Fisheye profiles use `cv::fisheye::undistortPoints`; legacy defaults still use `cv::undistortPoints`.
