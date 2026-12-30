# 智舱哨兵 · 基于边缘多模型与端云协同的智能座舱数字孪生监测系统

**人工智能系统实训 · 第 12 组 · 2026 年 12 月**　[课程审阅指南](docs/course-review.md) · [提交版本](https://github.com/white-0216/cabin-detection/tree/course-2026-final) · [核心代码](cabin-platform/) · [本地运行](#主平台快速启动)

一个摄像头同时观察前排两个座位。树莓派 5 在本地识别乘员姿态和安全带状态，浏览器把原始画面与双席数字孪生对齐到同一帧。需要辨别手边物品时，经授权再由千问复核主驾局部图。断网时，本地监测和基础提醒仍可运行。

## 课程审阅入口

提交包内含 **16 页技术报告、13 页汇报及对应 PDF、96 秒演示视频**。报告和视频随课程材料提交。查看代码和下列实验说明无需登录演示站。

| 从演示视频开始 | 可核对的内容 | 实现与实验 |
| --- | --- | --- |
| 00:00–00:25 | 六个模型怎样分别跟踪主副驾，手臂挡住肩带时怎样稳定读数 | [本地推理](cabin-platform/engine/local_infer.py) · [数字孪生](cabin-platform/web/js/twin.js) |
| 00:25–00:39 | 树莓派 5 的四核分工，单人相机与双席视频的吞吐差异 | [推理后端](cabin-platform/engine/accel_backends.py) · [实机对照](docs/validation/pi-cpu-vs-gpu-realtime-benchmark.md) |
| 00:39–01:12 | 如何区分手机贴耳、饮水等动作，云端不可用时保留哪些能力 | [双帧复核](cabin-platform/engine/driver_vision.py) · [问答与回退](cabin-platform/engine/llm_copilot.py) |
| 01:12–01:36 | 从告警记录跳回证据帧，核对五段录像上的安全带三态评测 | [指标计算](cabin-platform/engine/metrics_eval.py) · [评测说明](docs/course-review.md#如何理解实验数字) |

[在线回放](https://cabin.twzz.top/) · [开发与评测](https://cabin.twzz.top/?mode=eval) 需站点账号。也可按下方说明在本机打开随仓五段录像，无需树莓派或模型服务密钥。

**第一次看演示**　登录后选择「双人入座与抬手测试」，暂停在第 266 帧，对照主驾已系带和副驾未系带的提醒。打开「问答与复盘」（启用云模型后显示「AI 问答与复盘」），询问“刚才谁没系安全带？”，检查回答依据。网页版回放使用已保存的逐帧推理结果，上传新视频会重新运行本地视觉模型。

[PR #33](https://github.com/white-0216/cabin-detection/pull/33) 已将主驾视觉复核、主动解读和多轮复盘合入主干。基础告警可离线运行。识别具体分心行为需要单独授权，千问按候选动作复核两张主驾局部图。文字服务可配置 CPA 备用，图片只发千问。

## 平台可以做什么

| 使用场景 | 怎么操作 | 能看到什么 |
| --- | --- | --- |
| 回看已有演示 | 在「实时监测演示」选择录像并拖动时间轴 | 同一帧的原片与双席数字孪生画面，可以对照乘员姿态、安全带状态和事件发生时刻。 |
| 用自己的视频测试 | 在「开发与评测」选择「视频上传测试」，选择 MP4 和主驾位置，点击「开始识别」 | 系统对上传的视频重新推理。进入「标注与十二项指标」标注区间后，可以比较预测与人工标注。 |
| 在车载屏上看实时结果 | 给树莓派 5 接入 USB 摄像头，在车载屏选择「实时摄像头推理」 | 可以实时查看当前帧和推理耗时。通过网线直连的电脑也可抓拍；公网演示站提供回放和上传评测。 |
| 复核主驾动作 | 经授权后选择「千问智能识别」，可选「仅识别一次」或「同意并自动识别」 | 七类疑似行为、证据时刻和模型耗时。跳转候选点只定位，暂停时手动提交。 |
| 解释新告警 | 选择「AI 解读」或单独开启「主动介入」 | 核对文字解读的来源与耗时。历史次数可由本地记录直接计算。 |

**数据范围**　仓库随附五段录像和真值。小组部署另有四段授权素材，展示低头看手机、手机贴耳、饮水、单手托头，合计九段。额外素材不随代码分发，不计入五段基准。标注过的上传视频可能进入网页汇总，复现基准前请核对样本数。

<a id="双席数字孪生演示车载屏与四板块评测平台cabin-platform"></a>
<a id="主平台快速启动"></a>

## 在自己的电脑上运行

从仓库根目录执行。使用 Python 3.10 或更新版本；上传 MP4 做推理时，还需让系统能找到 FFmpeg 的 `ffmpeg` 和 `ffprobe` 命令。

```bash
cd cabin-platform
python -m pip install onnxruntime numpy pillow
python server.py --host 127.0.0.1 --port 18768 --local-open
```

浏览器打开 <http://127.0.0.1:18768/>。日常开发使用 `cabin-platform/`，其中 `server.py` 提供 HTTP 服务，`engine/` 负责分析和评测，`web/` 存放浏览器界面。树莓派车载屏的启动方式和网线直连配置见[主平台使用指南](cabin-platform/README.md)。

## 四个板块的交付与验收

进入「开发与评测 → 开发协同指南」，选择板块，按“现场复核”操作。验收记录写清提交号、设备或片段、实际结果与限制。看板记录保存在当前部署，需长期跟踪的问题可发到对应 GitHub 交流帖。

| 板块与指南 | 已交付 | 现场核对 | 交流帖 |
| --- | --- | --- | --- |
| [01 · 树莓派帧率与功耗](cabin-platform/README.md#module-01) | 树莓派 5 双席推理、功率及能效监测 | CPU 高精档历史测试约单人 30 FPS、双人 16 FPS，现场记录输入与档位 | [#26](https://github.com/white-0216/cabin-detection/issues/26) |
| [02 · 测试与评价指标](cabin-platform/README.md#module-02) | 十二项自动核算、三态混淆矩阵、CSV 导出 | 五段共 1,670 帧，3 个抬手事件的时间交并比为 98.09% | [#27](https://github.com/white-0216/cabin-detection/issues/27) |
| [03 · 大模型问答与复核](cabin-platform/README.md#module-03) | 七类主驾视觉复核、问答、主动解读、规则回退 | 区分本地直答、千问、CPA 和复用记录 | [#28](https://github.com/white-0216/cabin-detection/issues/28) |
| [04 · 前端视觉与交互](cabin-platform/README.md#module-04) | 双席数字孪生、网页分层展示、车载快捷追问 | 检查席位、时间轴和复核高亮同步 | [#29](https://github.com/white-0216/cabin-detection/issues/29) |

[登记实验结果](https://github.com/white-0216/cabin-detection/issues/new?template=01-progress-update.yml) · [发起跨板块联调](https://github.com/white-0216/cabin-detection/issues/new?template=02-cross-module-sync.yml) · [开发规范](docs/development.md)

### 近期重点工程更新速览（完整分板块历史见 [`cabin-platform/README.md`](cabin-platform/README.md)）

| 时间 | 板块 | 阶段指标 | 提交记录 | 更新内容摘要 |
| :--- | :--- | :--- | :--- | :--- |
| `2026-12-23` | 03 / 04 | 视觉复核与问答 | [#33](https://github.com/white-0216/cabin-detection/pull/33) | 两端显示调用来源与耗时，回退进度清除后续高亮。 |
| `2026-12-16` | 02 | 十二项评测 | [#31](https://github.com/white-0216/cabin-detection/pull/31) · [#32](https://github.com/white-0216/cabin-detection/pull/32) | 汇总按有效样本计数，支持主副驾明细和 CSV。 |
| `2026-12-11` | 全板块 | `看板 v5 + 24 条记录` | [`3a66c08`](https://github.com/white-0216/cabin-detection/commit/3a66c08) | 同步四大板块近期全部里程碑、核心指标与无损迁移逻辑至研发协作与评测台 |
| `2026-12-10` | `04 前端` | `标签偏移 0.00 px` | [`3b05691`](https://github.com/white-0216/cabin-detection/commit/3b05691) | 为感知时序定位与边缘硬件条引入等宽数字定宽槽位，消除 `1~3` 位跳变引发的 `CPU 高精` 抖动 |
| `2026-12-10` | `01 边缘` | `双人冷切 69.5 ms (-98%)` | [`83016f3`](https://github.com/white-0216/cabin-detection/commit/83016f3) | 树莓派 5 实测切换为主进程双线程串行姿态推理，消除 `fork+OpenMP` 首帧 `4.14 s` 阻塞并省内存 `21~102 MB` |
| `2026-12-10` | `01 / 04` | `静止跳变 0.0 px (-93%)` | [`ffb5b78`](https://github.com/white-0216/cabin-detection/commit/ffb5b78) | 引入 `3:4` 整数网格死区锁死 ROI、施密特置信度滞回与三点面部/连续躯干融合，根除周期跳格与静止抖动 |
| `2026-12-10` | `01 边缘` | `单人 29.8 FPS · 54°C` | [`fb36a06`](https://github.com/white-0216/cabin-detection/commit/fb36a06) | 落地 `libturbojpeg` 硬解、`ncnn` NEON ROI 裁剪、`OMP_WAIT_POLICY=PASSIVE` 与四核物理分区隔离 |
| `2026-12-09` | `01 / 02` | `采集 <0.2 ms · 实测报告` | [`ad753d9`](https://github.com/white-0216/cabin-detection/commit/ad753d9) · [`41da261`](https://github.com/white-0216/cabin-detection/commit/41da261) | 上线 Linux V4L2 `ioctl+mmap` 零拷贝采集与四路线（FP16 高精/极速 vs V3D Vulkan GPU）实测对比文档 |
| `2026-12-09` | `02 / 04` | `六类指标表 + 滑块门禁` | [`fb2dfe4`](https://github.com/white-0216/cabin-detection/commit/fb2dfe4) · [`80c3eb5`](https://github.com/white-0216/cabin-detection/commit/80c3eb5) | 上线六类产品级评价指标初步构想表、九宫格滑块防扫门禁、双视口 AR+数字孪生同步及防冗余测试规范 |

提交改动前，在仓库根目录运行 `python scripts/check.py`。[开发规范](docs/development.md) · [分支与提交约定](docs/workflow.md) · [基准集附录](cabin-platform/研发协作分工与六维评价指标方案.md)

## 早期 C++ 原型与实测记录

`greey0417/` 保存 C++ 推理代码和模型权重，当前主平台也使用其中的模型。`live-web/` 是端口 `8766` 的早期网页原型。复现实验、编译 C++ 或查阅历史性能数据时，可展开下面的说明。

<details>
<summary>原型功能、编译命令、USB 摄像头配置和性能数据</summary>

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

## 早期 C++ 原型的推理能力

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

主平台已完成树莓派实机采集与车载屏演示。独立测试仍需覆盖暗光、遮挡、更多乘员及连续运行场景。系统用于课程演示，不具备车辆控制或完整儿童遗留检测能力。

</details>
