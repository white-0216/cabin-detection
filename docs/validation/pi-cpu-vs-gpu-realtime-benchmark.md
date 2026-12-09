# 树莓派 5 实时推理双轨调优与同台对比实测报告（Cortex-A76 CPU vs VideoCore VII V3D GPU）

## 1. 评测目标与结论摘要

针对树莓派 5（BCM2712：四核 `2.4 GHz Cortex-A76` CPU + `960 MHz VideoCore VII V3D 7.1` GPU）在 `1280×800` 车载触控屏同开下的实时六模型前排感知场景，本轮完成了 **GPU 历史慢速瓶颈调优** 与 **CPU 硬件半精度指令（ARMv8.2 `asimdhp`）+ 同构轻量模型 + 常驻 SSE 零空隙推流** 的双轨实现与同台实测。

**实测核心结论：**
1. **此前 GPU 实测慢（`420.8 ms`、初始化 `102.2 s`）确实存在未调优因素，但调优后纯 V3D GPU 仍远慢于调优后的四核 A76 CPU**：
   - 切除非 Vulkan 算子（在 `conv_38` 处剥离尾部 5 个回退算子实现 `non_vk_layers = []`）并绑定常驻 `VkBlobAllocator` / `VkStagingAllocator` 后，Vulkan 模型加载耗时从 **`102.2 s` 降至 `0.9 s`（提速 113 倍）**。
   - 但在硬件架构层面，`V3D 7.1.10.2` **不支持硬件 FP16 与 INT8 算术（`fp16-a=0, int8-a=0`）**、无张量矩阵单元（`fp16-cm=0`）、无偏好共享局存（`prefer-slm=0`），且**全芯片仅 1 条硬件队列（`queueC=0[1]`）与 Wayland/Chromium 60Hz 车载大屏合成共享争抢**。因此即便在 100% 纯 Vulkan 零回退的 `FastestDet-352`（`227.3 ms`）、`MobileNetV3-Belt`（`140.5 ms`）与 `RTMPose conv_38` 主干（大屏同开 `474.0 ms`）上，V3D GPU 单算子吞吐仍比开启 `asimdhp` 的四核 A76 CPU 慢 **11 ~ 20 倍**。
2. **「CPU + V3D GPU 异构协同（`gpu_v3d_hetero`）」可行且能跑出 `20.5 FPS`**，通过独立后台线程将安全带分类异步卸载至 V3D GPU，验证了异构调度链路；但在 `1280×800` 大屏同开工况下，由于 V3D 单队列与屏幕渲染共享内存带宽与队列，综合帧率（`20.5 FPS`）略低于纯 CPU 同精度档（`22.0 FPS`），且多占用约 `39 MB` 驱动显存。
3. **开启 Cortex-A76 原生 ARMv8.2 `asimdhp`（FP16 半精度向量算术）的纯 CPU 路线全面胜出**：
   - **`CPU 高精`（`cpu_fp16_s`，原版 `RTMPose-S` 不换模型）**：上半身可见关键点相对 ORT-FP32 平均误差仅 **`0.45 px`（P95 `1.12 px`，亚像素级无损）**，车载屏实时平均帧率从 `ORT 基线` 的 `12.6 FPS` 跃升至 **`22.0 FPS`**（双人满载 `12.5 FPS`）。
   - **`CPU 极速`（`cpu_fp16_tiny`，融合 L2Norm 防溢出的 `RTMPose-Tiny`）**：实时 `/dev/video0` 实测平均帧率达到 **`26.9 ~ 27.0 FPS`**（单帧均值 **`32.8 ms`**、最快 **`15.9 ms`**，双人满载 **`17.1 FPS`**），核心温度反而比 ORT-FP32 基线降低 **`4.5 °C`**（`64.5 °C -> 60.0 °C`），内存降至 **`244.7 MB`**，已设为树莓派默认引擎，并在车载屏底部开放一键实时热切换对比。

---

## 2. 测试硬件与软件环境

- **设备**：Raspberry Pi 5 Model B（BCM2712，`4 × Cortex-A76 @ 2.40 GHz`，`throttled=0x0` 全程零降频）
- **指令集与 GPU 驱动**：ARMv8.2-A（`fp asimd fphp asimdhp asimdrdm asimddp`）；GPU 为 `V3D 7.1.10.2`（Mesa V3DV `24.2.8`，Vulkan `1.2.289`）
- **推理运行时**：Python `3.11.2`、`onnxruntime 1.18.1`、`ncnn 1.0.20261020`
- **显示与采集工况**：`HDMI-A-1` 物理连接 `1280×800` 车载触控屏（Wayland + Chromium Kiosk 全屏同开），`/dev/video0` UVC 摄像头 `640×360@30fps` 零缓冲 MJPEG 直出 + `GET /api/device/events` SSE 连续骨骼流

---

## 3. 单模型无干扰算子级横评（8 组实车乘员 ROI 样本）

统一采用与历史实验相同的 8 张车内乘员裁剪输入（`256×192` RGB），以 `ORT-CPU FP32 (RTMPose-S)` 为坐标基准统计上半身关键点（`0..10`）像素偏差：

| 模型与推理后端 | 线程数 | 单次平均耗时 | P95 耗时 | 纯模型吞吐 | 上半身平均/P95 像素偏差 | 备注 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ORT-CPU FP32` · `RTMPose-S` | 2T | `77.89 ms` | `87.82 ms` | `12.8 FPS` | `0.00 / 0.00 px` | 跨平台标准基线 |
| `ORT-CPU QDQ-INT8` · `RTMPose-S` | 2T | `67.38 ms` | `76.65 ms` | `14.8 FPS` | `13.67 / 56.41 px` | ORT ARM64 QDQ 加速有限且 SiLU 量化掉点明显，淘汰 |
| `ORT-CPU FP32` · `RTMPose-Tiny` | 2T | `45.31 ms` | `51.11 ms` | `22.1 FPS` | `7.12 / 32.97 px` | 官方同构小模型 FP32 |
| **`ncnn-CPU FP16 (asimdhp)` · `RTMPose-S`** | **2T** | **`40.58 ms`** | **`47.03 ms`** | **`24.6 FPS`** | **`0.45 / 1.12 px`** | **亚像素无损，比 ORT-FP32 快 1.92 倍** |
| **`ncnn-CPU FP16 (asimdhp)` · `RTMPose-Tiny`** | **2T** | **`27.13 ms`** | **`41.52 ms`** | **`36.9 FPS`** | **`6.97 / 33.50 px`** | **融合 `Reduction L2Norm` 消除 FP16 平方和溢出** |
| `ncnn-V3D Vulkan GPU` · `RTMPose-S conv_38` 主干 | V3D | `621.40 ms` | `649.45 ms` | `1.6 FPS` | — | `non_vk_layers=[]` + 常驻显存池，初始化 `0.9s` |
| `FastestDet-352`（ORT / **CPU-FP16** / V3D-GPU） | 2T / V3D | `33.5` / **`18.2`** / `227.3 ms` | — | `29.8` / **`55.0`** / `4.4 FPS` | — | 纯卷积 `non_vk_layers=[]`，CPU-FP16 快于 GPU **12.5 倍** |
| `MobileNetV3-Belt`（ORT / **CPU-FP16** / V3D-GPU） | 2T / V3D | `19.4` / **`6.9`** / `140.5 ms` | — | `51.6` / **`145.6`** / `7.1 FPS` | — | 纯卷积 `non_vk_layers=[]`，CPU-FP16 快于 GPU **20.4 倍** |

> 注：所有后端在 `4` 线程下均因与系统/浏览器线程跨核同步争用而慢于 `2` 线程（例如 `ncnn-CPU FP16 RTMPose-S` 4T 为 `156.9 ms` vs 2T `40.6 ms`），实证 `2` 线程为树莓派 5 车载屏同开的最佳配置。

---

## 4. 整机端到端实测对比（`1280×800` 车载大屏同开 + SSE 实时流）

在树莓派物理车载屏服务 `cabin-platform-kiosk.service` 运行状态下，通过正式 `/api/device/backend` 与 `/api/device/events` 接口实测完整六模型流水线（含 `1:3` 跟踪框复用与 `1:2` 安全带稳态缓存）：

| 后端档位（车载屏胶囊） | 实时 `/dev/video0` 单人实测平均帧率 (`avg_fps`) | 实时单帧均值 / 最快耗时 | 单人基准流 (`female-single`) | 双人满载流 (`driver-gesture` 2/2) | 核心温度 / 主频 | 进程内存 (`RSS`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`CPU 极速` (`cpu_fp16_tiny`) [默认]** | **`26.9 ~ 27.0 FPS`** | **`32.8 ms` / `15.9 ms`** | **`28.8 FPS`** (`32.2 ms`) | **`17.1 FPS`** (`55.9 ms`) | **`60.0 °C` · 2.4 GHz** | **`244.7 MB`** |
| **`CPU 高精` (`cpu_fp16_s`)** | **`22.0 FPS`** | **`43.0 ms` / `27.6 ms`** | **`21.3 FPS`** (`44.4 ms`) | **`12.5 FPS`** (`76.9 ms`) | `61.7 °C` · 2.4 GHz | `286.2 MB` |
| **`GPU·异构` (`gpu_v3d_hetero`)** | **`20.5 FPS`** | `44.9 ms` / `28.7 ms` | **`21.6 FPS`** (`43.5 ms`) | **`12.2 FPS`** (`79.4 ms`) | `62.8 °C` · 2.4 GHz | `325.2 MB` |
| **`ORT 基线` (`cpu_ort_fp32`)** | `12.6 ~ 13.0 FPS` | `74.0 ms` / `53.3 ms` | `14.1 FPS` (`68.2 ms`) | `7.5 FPS` (`131.1 ms`) | `64.5 °C` · 2.4 GHz | `341.2 MB` |
| `纯 GPU 主干` (`gpu_v3d_pose` 对照) | `2.1 FPS` | `474.0 ms` / `455.0 ms` | `2.2 FPS` (`460.9 ms`) | `1.1 FPS` (`939.1 ms`) | `60.6 °C` · 2.4 GHz | `344.1 MB` |

*(注：第一版优化前初始基线为 `3.5 ~ 4.4 FPS` / `228 ~ 282 ms`，当前默认 `CPU 极速` 档端到端实测平均帧率提升超过 **6 倍**，且所有档位在 `driver-gesture` 双人片段上均 100% 正确检出 `2/2` 乘员与 `fastened` 安全带状态。)*
