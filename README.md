# 树莓派智能座舱监测

在树莓派 5 上对车内视频逐帧运行 AI 模型，识别乘员、人体骨架和安全带等状态，通过浏览器实时查看结果。完整模式还接入人脸、年龄与性别、儿童座椅朝向、单目深度和身体属性分析。

**当前是已跑通视觉处理与网页展示的课程项目原型。** 摄像头和 LCD 实机接入、毫米波雷达、车辆 CAN、呼吸检测、儿童遗留告警及整车联动尚未完成。模型输出不代表已经达到准确率或安全验收要求。

## 当前能力

| 部分 | 当前状态 |
| --- | --- |
| 乘员检测、17 点骨架、安全带三分类 | 已在树莓派上运行 |
| 人脸、年龄/性别、深度和体型 | 完整模式已接入，效果和测量精度需验证 |
| 儿童座椅及朝向 | 模型和流程已接入，缺专项样本验证 |
| 危险姿态 | 有骨架几何规则，未实现头部距仪表台 20 cm 的实际距离判断 |
| 座位区域 | 前排区域和后排统计；后排左中右独立状态尚未完整实现 |
| 网页控制 | 开始、暂停、继续、停止、模式切换、循环推理 |
| 硬件加速 | 当前 ONNX Runtime CPU；RKNN 需要 Rockchip NPU；ncnn/Vulkan GPU 路线未验证 |

视频输入是预录的，网页结果是树莓派现场重新计算的，不是播放提前推理好的结果录像。随仓库提供的输入来源本身已有标注框，只适合验证流程和速度，不能用于独立准确率评估。

## 技术栈

- C++17、OpenCV：视频读取、前后处理、骨架绘制和状态分析。
- ONNX Runtime 1.18.1：执行 FastestDet、RTMPose、MobileNetV3、UltraFace、Lite-Mono 等模型。
- Python 3 标准库：推理进程控制和 HTTP 服务。
- HTML、CSS、原生 JavaScript：网页界面；JPEG 与 JSON 携带同帧画面和状态。
- CMake、GCC、FFmpeg：编译和输入视频处理。

## 在树莓派上运行

已验证的原部署环境为 Raspberry Pi 5 16 GB、Debian 12 ARM64、OpenCV 4.6。仓库包含两种模式用到的 8 个 ONNX 模型和 ARM64 ONNX Runtime，无需额外下载模型或使用 Git LFS。

```sh
git clone https://github.com/white-0216/cabin-detection.git
cd cabin-detection
sudo apt update
sudo apt install -y build-essential cmake libopencv-dev ffmpeg python3
sh build.sh
python3 prepare-input.py
sh start-web.sh
```

本机浏览器打开 `http://127.0.0.1:8766/`，选择“位姿＋安全带”并点击开始推理。需要电脑通过局域网查看时，将绑定地址设为树莓派当前的局域网 IP，例如：

```sh
DMS_WEB_HOST=192.168.137.42 sh start-web.sh
```

然后电脑打开 `http://192.168.137.42:8766/`。示例 IP 需按实际网络修改，浏览器访问地址应与绑定地址一致。本服务用于可信局域网演示，没有账户登录，未配置开机自启；终端前台运行时按 Ctrl+C 停止。

### 命令行推理

```sh
sh run-demo.sh --profile pose --frames 180 --save-video --tag pose-demo
sh run-demo.sh --profile full --frames 180 --save-video --tag full-demo
```

结果写入 `results/<tag>/`，包括日志、耗时、JSON 状态和视频。同名 tag 再次运行会覆盖该次输出。使用自有视频时可以传绝对路径：

```sh
sh run-demo.sh --profile pose --input /absolute/path/to/video.mp4 --frames 180 --tag own-video
```

真实摄像头的命令行入口如下，但该硬件路径尚未实测，默认网页仍使用示例视频：

```sh
sh run-demo.sh --profile pose --camera 0 --frames -1 --display --no-roi --tag camera-demo
```

安装位置变化后需要重新配置座位区域和相机参数。`--no-roi` 只是排查输入用法，不代表完成座位标定。网页两种模式的参数在 `config/pose.json` 和 `config/full.json`，`{ROOT}` 在启动时替换为仓库位置。

## 已有性能记录

此前树莓派上同一段 640×480 视频各处理 180 帧，核心处理统计去掉前 5 帧：

| 模式 | 核心平均耗时 | 核心速度 | 此前网页更新速度 |
| --- | ---: | ---: | ---: |
| 位姿 | 86.33 ms | 11.58 FPS | 约 9–11 FPS |
| 完整 | 652.42 ms | 1.53 FPS | 约 1.5 FPS |

核心计时不含全部绘图、文件保存和传输开销。以上为原部署实测，本次仓库整理没有重新进行树莓派编译或性能测试；当时 SSH 连接被设备关闭。完整模式的主要耗时来自 Lite-Mono。是否能通过 GPU 提速需要另外做适配和对照测试。

## 目录

```text
greey0417/             C++ 源码、模型、配置、ARM64 运行库
live-web/             实时网页和 Python HTTP 服务
live-worker.py        启动 C++ 推理并传递同帧结果
config/               两种模式的可迁移启动参数
samples/              随原项目提供的已标注视频
docs/                 小组介绍 Word、原部署记录和性能数据
assets-manifest.json  模型、运行库、示例视频的来源与 SHA-256
build.sh              CPU 路线编译
prepare-input.py      准备裁剪后的视频输入
start-web.sh          启动网页
run-demo.sh            命令行推理入口
```

## 项目说明和后续方向

- [小组交流 Word](docs/智能座舱项目介绍_小组交流版_20261112.docx)：通俗介绍、技术栈、与原方案的差距以及 NPU/GPU 说明。
- [原树莓派部署与实测记录](docs/pi-validation.md)：历史部署路径和测试过程，启动以本 README 为准。
- [素材和第三方说明](docs/provenance.md)：本次整理范围及来源。

建议优先接通干净视频或真实摄像头、LCD，核对主副驾映射，使用人工标注样本检查安全带和危险姿态，再尝试性能优化。识别到儿童或儿童座椅不等于完成儿童遗留检测，网页显示状态也不等于已经接入车辆安全系统。
