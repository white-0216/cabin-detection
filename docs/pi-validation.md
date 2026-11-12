# 智能座舱项目：树莓派部署与实测

日期：2026-11-09。设备：Raspberry Pi 5，16 GB，Debian 12，ARM64。

## 已完成

- 安装 OpenCV 4.6.0 C++ 开发依赖：32 个新包、12 个相关依赖更新，0 个删除。树莓派外网下载异常，因此在 Windows 通过 HTTPS 下载，按照 apt 元数据核验 SHA-256，传到树莓派再次核验后离线安装。
- 使用包内 ARM64 ONNX Runtime 1.18.1，完成 C++17 Release 编译；RKNN、CUDA、可选 Orbbec 采集工具关闭。
- 实际执行图片推理；完整模式和位姿模式分别处理 180 帧视频，退出码均为 0，日志没有 pipeline 异常，输出 JSON 可解析，输出视频均为 180 帧。
- 修复原 `visualization.cpp` 的骨架绘制顺序：原来先画骨架，随后新建画布并复制输入图像，使骨架被覆盖。现在在画布初始化后绘制。
- 添加可选 ONNX CPU 线程参数；比较 1/2/4 线程后，启动脚本使用每个相关模型 2 个算子线程、关闭线程忙等。未设置环境变量时，C++ 后端保留原线程设置。
- 改动前后的彩色样例，4 条结构化人物结果文本完全一致；该检查只确认这个样例的输出未因显示修复和线程调整改变，不代表完整精度评估。
- 旧项目目录、Python 环境和旧服务未执行清理或停用。修改前的源码及基线程序保存在新项目目录中。

## 实测结果

同一段 640×480 输入、各 180 帧。稳态计算去掉前 5 帧；每帧计时来自 C++ pipeline 日志，包含模型和 pipeline 内前后处理，不包含主程序绘图、JSON 写入、视频编码。

| 配置 | 稳态平均耗时 | 稳态处理速度 | 整批平均速度 | 峰值内存 | 采样最高温度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整流程：检测、位姿、安全带、人脸、年龄/性别、单目深度等 | 652.42 ms/帧 | 1.53 FPS | 1.45 FPS | 583.84 MiB | 66.1°C |
| 位姿模式：检测、位姿、安全带 | 86.33 ms/帧 | 11.58 FPS | 8.73 FPS | 342.22 MiB | 63.9°C |

整批速度 = 180 / 进程运行总秒数，包含模型加载/预热、绘图、状态文件、视频保存和退出；监测脚本每 0.5 秒轮询，末尾可能包含不足 0.5 秒的轮询余量。它不是实际摄像头采集到屏幕显示的端到端延迟。

- 完整模式用时 124.20 秒；位姿模式用时 20.63 秒。
- 模型预热日志：完整模式 1416 ms（10 个模型会话）；位姿模式 443 ms（4 个会话）。预热耗时不等于全部启动耗时。
- 运行期间采样 CPU 频率为 2.4 GHz；运行后 `vcgencmd get_throttled` 返回 `0x0`。
- 全流程原配置在前 60 帧上的稳态速度是 1.30 FPS。线程探索的前 25 帧中，1/2/4 线程分别为 1.25/1.60/1.57 FPS；最终完整流程的 180 帧结果为 1.53 FPS。测试长度不同，不能把它们当作严格同条件的提升比例。
- 完整流程主要瓶颈是 Lite-Mono 单目深度推理。位姿模式不提供单目深度、年龄/性别、人脸等完整功能，相关字段可能为 N/A/unknown。

## 效果与限制

1. 已看到人物框和真实推理得到的骨架；视频 180 帧中，179 帧日志记录了至少一次位姿推理，其余帧没有选中的前排位姿目标。
2. 红外视频存在背景误检、人脸漏检和分类波动。没有人工真值，不能给出准确率，也不能将当前结果视为完成座舱算法验收。
3. 输入来自包内的 `out_onnx.mp4`，它已经带标注。本次裁掉右侧旧信息面板，只保留左侧 640×480 相机区域，用 FFV1 保存前 180 帧；旧检测框依然存在，会干扰模型。输入来源和变换记录在树莓派 `validation-inputs/provenance.json`。
4. 彩色图片是户外多人样例，只用于证明图片推理及骨架可视化工作；座位、身高、体型和仪表台风险字段在该图片上不具备实际座舱意义。
5. 尚未识别到可用的摄像头采集设备，两个 HDMI 接口未连接。本次完成离线图像/视频推理验证，尚未验证真实相机采集和 LCD 实机显示。
6. 摄像头内参、前排座位 ROI、仪表台 ROI、深度/体型标定需与实际安装匹配。没有真实深度输入；单目估计不能当作已经验证的毫米测量。
7. 输出 MP4 使用源视频的 30 FPS 时间轴，播放会比树莓派实际处理快；不能用播放器播放速度代替本报告的实测推理速度。

## RKNN 的影响

RKNN Runtime 面向 Rockchip NPU。这台 Pi 5 使用 Broadcom BCM2712，无法直接运行本项目的 Rockchip NPU 加速后端；安装 RKNN 软件或更换 Ubuntu/Debian 不能补出这块硬件。

已有 ONNX 模型使 CPU 路线能够实际运行。当前直接影响是全流程速度、CPU 占用及散热压力；不能仅凭没有 NPU 就判定模型精度下降。本轮未做 ONNX 与量化 RKNN 的逐模型输出对比。

官方说明：

- https://github.com/airockchip/rknn-toolkit2
- https://www.raspberrypi.com/products/raspberry-pi-5/
- https://onnxruntime.ai/docs/performance/tune-performance/threading.html

## 树莓派运行

项目所在目录：`/home/piadmin/projects/greey0717-review-20261109`

位姿展示（无窗口，保存视频及 JSON）：

```sh
cd /home/piadmin/projects/greey0717-review-20261109
sh run-demo.sh --profile pose --frames 180 --save-video --tag pose-demo
```

完整模式：

```sh
sh run-demo.sh --profile full --frames 180 --save-video --tag full-demo
```

结果在 `results/<tag>/`：`inference.log`、`metrics.json`、`command.json`、`ui_state.json`、`visualization.mp4`。重复使用同一个 tag 会覆盖该次测试的输出。

图片（图片可视化输出为 `pipeline_out.jpg`）：

```sh
sh run-demo.sh --profile pose --image --input modules/FastestDet/3.jpg --no-roi --tag image-demo
```

连接摄像头和屏幕后，可在树莓派本机图形终端尝试以下命令。此硬件路径尚未实测，设备编号需要与实际相机一致：

```sh
sh run-demo.sh --profile pose --camera 0 --frames -1 --display --no-roi --tag live-pose
```

重新编译：

```sh
sh build.sh
```

## 改动与证据

- 修改前源码：树莓派 `original-source/`；基线可执行程序：`person_pipeline_app.baseline`。
- 本机 `pi-changes.patch`、`pi-changes.json`、`patched-source/` 保存 7 个源码文件的变更与 SHA-256。
- `run-demo.sh`、`run-pi.py`：启动与资源监测。
- `results/summary.json`：各轮性能摘要。
- `results/verification.json`：退出码、帧数、错误日志扫描、JSON 与样例回归检查。
- `results/cabin-full-final/`、`results/cabin-pose-final/`：两种模式完整记录和输出视频。
- `results/image-full-fixed/pipeline_out.jpg`：彩色图片骨架可视化。
- `results/cabin-image-fixed/pipeline_out.jpg`：已有红外标注样本再次推理的输出，包含误检。

建议课程展示先使用位姿模式，下一步用真实相机的未标注输入校准 ROI、检查误检和关键点稳定性，再决定是否接回完整深度流程。
