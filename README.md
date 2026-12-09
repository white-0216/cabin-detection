# 树莓派智能座舱监测

本项目通过车内摄像头或 MP4 视频识别主副驾乘员、人体骨架、安全带和危险姿态。当前课程演示和小组开发使用 `cabin-platform/`。队友可以直接访问[线上演示与协作站](https://cabin.twzz.top/)。

| 你想做什么 | 从哪里开始 |
| --- | --- |
| 本地运行演示、回放片段或上传 MP4 评测 | [主平台使用指南](cabin-platform/README.md)，默认端口 `18768` |
| 在树莓派车载屏或网线直连电脑上实时抓拍 | [相机接入、SSH 主机校验与抓拍租约](cabin-platform/README.md#网线直连抓拍) |
| 参与小组开发 | [树莓派性能](cabin-platform/README.md#module-01) · [测试与评测](cabin-platform/README.md#module-02) · [大模型态势介入](cabin-platform/README.md#module-03) · [前端交互](cabin-platform/README.md#module-04) |
| 复现早期 C++ 检测流程 | [在树莓派上运行 C++ 原型](#在树莓派上运行)，网页端口 `8766` |

<a id="双席数字孪生演示车载屏与四板块评测平台cabin-platform"></a>

## 主平台快速启动

在仓库根目录执行以下命令，再用浏览器打开 `http://127.0.0.1:18768/`。主平台复用仓库内的 `greey0417/models/`，可以在没有树莓派的电脑上做六模型视频推理、双席数字孪生演示和指标评测。实时抓拍需要接入树莓派摄像头。

```bash
cd cabin-platform
pip install onnxruntime numpy pillow
python server.py --host 127.0.0.1 --port 18768 --local-open
# 浏览器打开 http://127.0.0.1:18768/
# 树莓派车载屏纯净终端模式：python server.py --host 127.0.0.1 --port 18768 --car-screen
```

各板块可结合调研自主确定研究路线和评价指标。[研发协作分工与六维评价指标方案](cabin-platform/研发协作分工与六维评价指标方案.md)

---

在树莓派 5 上对 USB 摄像头或已有视频逐帧运行 AI 模型，识别乘员、人体骨架和安全带等状态，通过浏览器实时查看结果。完整模式还接入人脸、年龄与性别、儿童座椅朝向、单目深度和身体属性分析。

**当前是已跑通视觉处理与网页展示的课程项目原型。** 已在树莓派连接的屏幕上演示 USB 摄像头实时推理。毫米波雷达已验证控制串口，测量数据接入、车辆 CAN、呼吸检测、儿童遗留告警和整车联动仍待开发。检测效果需用人工标注素材验收。

<a id="没有树莓派也能开发网页"></a>

## 运行早期网页原型的模拟模式

只需 Python 3.10+，在仓库根目录运行：

```sh
python live-web/serve.py --mode mock
```

打开 `http://127.0.0.1:8766`。Windows 也可用 `py -3`，Linux/macOS 可用 `python3`。页面明确标注模拟模式，可测试推理中、组员占用、完成、异常、暂停恢复和删除当前模拟结果；不需要模型运行依赖或摄像头。模拟数据不代表实际识别效果，删除不涉及真实文件。

前端可切换四个检测场景，大模型同学可直接读取脱敏事件，测试同学可在树莓派批量处理视频。[小组联调、样例与恢复](docs/team-inference.md)

- [小组启动、分支协作与发布](docs/workflow.md)
- [开发规则、五人职责和固定路径](docs/development.md)
- [本地接口和状态契约](docs/api.md)
- [AI 开发入口](AGENTS.md)
- [本批验证记录](docs/validation/local-development.md)
- [无训练提速对照实验：速度、效果与采用结论](docs/validation/pi-inference-comparison.md)

统一检查：`python scripts/check.py`。模拟服务无需安装任何 Python 第三方包。

## 真实推理当前能力

| 部分 | 当前状态 |
| --- | --- |
| 乘员检测、17 点骨架、安全带三分类 | 已在树莓派上运行 |
| 人脸、年龄/性别、深度和体型 | 完整模式已接入，效果和测量精度需验证 |
| 儿童座椅及朝向 | 模型和流程已接入，缺专项样本验证 |
| 危险姿态 | 有骨架几何规则，未实现头部距仪表台 20 cm 的实际距离判断 |
| 座位区域 | 前排区域和后排统计；后排左中右独立状态尚未完整实现 |
| 网页控制 | 开始、暂停、继续、停止；停止后切换模式/输入；USB 摄像头和已有视频；视频循环推理 |
| 硬件加速 | 正式流程使用 ONNX Runtime CPU；独立 RTMPose ncnn/Vulkan GPU 实验已跑通但明显更慢，未切换正式流程；RKNN 需要 Rockchip NPU |

选择 USB 摄像头时，输入来自现场采集的最新画面；选择已有视频时，输入是预录的。两种模式的网页结果都由树莓派现场重新计算，不是播放提前推理好的结果录像。随仓库提供的视频本身已有标注框，只适合验证流程和速度，不能用于独立准确率评估。

## 技术栈

- C++17、OpenCV：视频读取、前后处理、骨架绘制和状态分析。
- ONNX Runtime 1.18.1：执行 FastestDet、RTMPose、MobileNetV3、UltraFace、Lite-Mono 等模型。
- Python 3 标准库：推理进程控制和 HTTP 服务。
- HTML、CSS、原生 JavaScript：网页界面；JPEG 与 JSON 携带同帧画面和状态。
- CMake、GCC、FFmpeg：编译和输入视频处理。

<a id="在树莓派上运行"></a>

## 在树莓派上运行 C++ 原型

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

本机浏览器打开 `http://127.0.0.1:8766/`，选择“USB 摄像头”或“已有演示视频”，选择“位姿＋安全带”并点击开始推理。需要电脑通过局域网查看时，将绑定地址设为树莓派当前的局域网 IP，例如：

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

USB 摄像头命令行入口如下，已用 WebCamera UVC 设备在 640×480 下完成取流和推理检查。网页也可以直接选择 USB 摄像头：

```sh
sh run-demo.sh --profile pose --camera 0 --frames -1 --display --no-roi --tag camera-demo
```

网页默认使用 `/dev/video0`。设备编号变化时，可设置 `DMS_CAMERA_DEVICE=/dev/v4l/by-id/实际设备名-video-index0` 后启动服务。安装位置变化后需要重新配置座位区域和相机参数。摄像头模式不使用旧演示视频的座位区域和相机参数文件，而使用未标定的默认参数；`--no-roi` 也不代表完成标定。网页两种模式的基础参数在 `config/pose.json` 和 `config/full.json`，`{ROOT}` 在启动时替换为仓库位置。

摄像头模式使用最新帧，避免慢速推理积累大量旧画面；暂停、继续、停止、两种输入切换和完整模式已通过检查。当前室内窗边场景出现了背景物体被误判为乘员的情况，人物识别效果还需要让人进入画面后继续验证。参见 [摄像头配置记录](docs/usb-camera-20261113.md)。

## 已有性能记录

此前树莓派上同一段 640×480 视频各处理 180 帧，核心处理统计去掉前 5 帧：

| 模式 | 核心平均耗时 | 核心速度 | 此前网页更新速度 |
| --- | ---: | ---: | ---: |
| 位姿 | 86.33 ms | 11.58 FPS | 约 9–11 FPS |
| 完整 | 652.42 ms | 1.53 FPS | 约 1.5 FPS |

核心计时不含全部绘图、文件保存和传输开销。以上为原部署实测，本次仓库整理没有重新进行树莓派编译或性能测试；当时 SSH 连接被设备关闭。完整模式的主要耗时来自 Lite-Mono。是否能通过 GPU 提速需要另外做适配和对照测试。

## 目录

```text
cabin-platform/       当前主平台，README.md 包含启动、相机接入与四板块开发指南
  server.py           平台 HTTP 服务（18768）
  engine/             推理、设备接入、评测与协作逻辑
  web/                平台前端页面、样式和脚本
greey0417/             C++ 源码、模型、配置、ARM64 运行库
live-web/             同一网页、HTTP/会话服务、真实/模拟适配、assets 与合成 fixtures
live-worker.py        启动 C++ 推理并传递同帧结果
config/               两种模式的可迁移启动参数
samples/              随原项目提供的已标注视频
docs/                 小组介绍 Word、原部署记录和性能数据
tests/                离线行为回归和可选浏览器验收
scripts/              统一离线检查及可选树莓派检查
AGENTS.md             AI 开发硬约束与文档入口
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

建议继续验证真实人物的摄像头画面，接通 LCD，核对主副驾映射，使用人工标注样本检查安全带和危险姿态，再尝试性能优化。识别到儿童或儿童座椅不等于完成儿童遗留检测，网页显示状态也不等于已经接入车辆安全系统。
