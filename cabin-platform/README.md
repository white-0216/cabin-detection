# 智能座舱交互监测平台（`cabin-platform`）

面向《人工智能系统实训》构建的前排双席多模型协同座舱感知演示、车载触控屏直显与四板块并行研发评测平台（线上演示与协作站：https://cabin.twzz.top/ ）。

## 一、三步本地快速启动（无需连接树莓派硬件）

```bash
# 1. 安装基础推理依赖（仅需首次执行，零第三方 Web 框架依赖）
pip install onnxruntime numpy pillow

# 2. 启动本机开发与全功能协作评测服务（含演示台 + 研发协作与评测台）
python server.py --host 127.0.0.1 --port 18768 --local-open

# （树莓派 1280×800 车载触控屏专属纯净终端模式：隐藏研发评测台，顶栏一键直切 /dev/video0 实时推理与边缘硬件仪表）
# python server.py --host 127.0.0.1 --port 18768 --car-screen

# 3. 浏览器打开
# http://127.0.0.1:18768/
```

### 网线直连抓拍

在树莓派本机，平台检查设备树型号和 `/dev/video0`。在直连电脑上，探测与抓拍使用同一套 OpenSSH 配置，默认连接 `piadmin@192.168.137.42`。首次连接时，在树莓派控制台查看主机公钥指纹（例如 `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`），核对电脑 SSH 客户端显示的对应指纹后，将该主机加入运行服务账号的 `known_hosts`。使用 `--pi-ssh-key` 或 `CABIN_PI_SSH_KEY` 指定登录私钥。主机公钥未知或不匹配时，网线抓拍保持关闭。公网域名模式提供回放和上传推理，并禁用主动抓拍。

连续采集由当前标签页持有租约。暂停或离开页面时释放相机。页面异常退出时，最后一次采集结束 10 秒后可重新取得租约，新会话从第一帧开始计算安全带投票与乘员属性。

---

## 二、四大板块代码领地、协作互动与初步构想参考（零合并冲突架构）

> **重要说明**：以下四个板块列出的研究切入点与六类评价指标均属于**初步构想**，仅用于为大家提供起步参考思路，**并非固定或硬性任务要求**。实际推进中，各板块同学完全可以根据自己的文献调研、行业方案对比与实验结果自主拟定路线，自由修改或增删具体方案与指标。

### 成员如何在 GitHub 同步进展与互动交流？

1. **在板块专帖直接评论互动**：点击下方对应板块的 **GitHub 交流专帖（`#26` ~ `#29`）**，直接在评论区贴实测数据、对比表格、截图、认领下一步计划或 `@` 队友讨论。
2. **用表单结构化登记实验记录**：点击 **[📊 登记板块阶段进展表单](https://github.com/white-0216/cabin-detection/issues/new?template=01-progress-update.yml)** 或 **[💬 发起跨板块接口联调](https://github.com/white-0216/cabin-detection/issues/new?template=02-cross-module-sync.yml)**，按引导下拉填写即可。
3. **代码 PR 自动挂入时间线**：提交 Pull Request 时勾选 PR 模板中的板块并保留 `Ref #26`~`#29`，GitHub 会自动将 PR 挂载到该板块交流帖的时间线中，同时也可在[线上研发协作与评测台](https://cabin.twzz.top/)同步查看。

`server.py` 与 `engine/contract.py` 已解耦为公共宿主底座，四个协作板块日常仅需在各自代码目录内迭代，并行提交 Pull Request 互不冲突：

| 协作板块 | 当前已达标核心指标 | 建议代码目录与文件 | 指南与更新记录 | GitHub 交流专帖 |
| :--- | :--- | :--- | :--- | :--- |
| **01 · 树莓派帧率与功耗** | `单人 ~30 FPS · 4.77 W (5.75 FPS/W)` | [`engine/local_infer.py`](./engine/local_infer.py)、[`engine/accel_backends.py`](./engine/accel_backends.py)、[`engine/pi_bridge.py`](./engine/pi_bridge.py) | [查看 01 板块详情 ↓](#module-01) | [💬 进入 #26 交流帖](https://github.com/white-0216/cabin-detection/issues/26) |
| **02 · 测试与评价指标** | `12 项指标 · 五段回放 Macro-F1 93.64%` | [`engine/metrics_eval.py`](./engine/metrics_eval.py)、[`data/eval/`](./data/eval/)、[`../docs/validation/`](../docs/validation/) | [查看 02 板块详情 ↓](#module-02) | [💬 进入 #27 交流帖](https://github.com/white-0216/cabin-detection/issues/27) |
| **03 · 大模型态势介入** | `本地规则兜底 (<2 ms) · 跃迁触发已接入` | [`engine/llm_copilot.py`](./engine/llm_copilot.py) | [查看 03 板块详情 ↓](#module-03) | [💬 进入 #28 交流帖](https://github.com/white-0216/cabin-detection/issues/28) |
| **04 · 前端视觉与交互** | `双视口 AR+孪生同步 · 实时功率/能效仪表` | [`web/index.html`](./web/index.html)、[`web/js/`](./web/js/)、[`web/styles/cockpit.css`](./web/styles/cockpit.css) | [查看 04 板块详情 ↓](#module-04) | [💬 进入 #29 交流帖](https://github.com/white-0216/cabin-detection/issues/29) |

---

<a id="module-01"></a>
### 01 · 树莓派帧率与功耗

- **成员互动与进度登记**：[💬 进入 01 板块 GitHub 交流专帖（#26，可直接评论同步数据与讨论）](https://github.com/white-0216/cabin-detection/issues/26) · [📊 填写进展登记表单](https://github.com/white-0216/cabin-detection/issues/new?template=01-progress-update.yml)
- **相关代码目录**：[`engine/local_infer.py`](./engine/local_infer.py)、[`engine/accel_backends.py`](./engine/accel_backends.py)、[`engine/pi_bridge.py`](./engine/pi_bridge.py)、[`deploy/`](./deploy/)（特性分支可参考：`feat/pi-fps-xxx`）
- **目前已打通的基础能力**：
  - 树莓派 5 本机 USB 摄像头 `/dev/v4l/by-id` 自动防漂移寻址（兼容 `/dev/video0` 漂移至 `/dev/video1` 并过滤片上 ISP 节点）、Linux 原生 `V4L2 ioctl + mmap` 双缓冲零拷贝直采（`< 0.2 ms` 帧缓冲滞后）、`libturbojpeg` NEON SIMD 硬解与严格主机公钥网线直连抓拍已跑通；
  - 板载 Renesas `DA9091` PMIC 12 路电源轨实时功率（`W`）与能效比（`FPS/W`）非阻塞遥测已接入（`Cores 0-1` 后台采样零阻塞，车载屏常开待机 `2.56 W`，真实相机实时推理 `CPU 极速 4.33 W / 6.89 FPS/W`、`CPU 高精 4.77 W / 5.75 FPS/W`）；
  - Cortex-A76 ARMv8.2 原生 FP16 多后端热切换（`CPU 高精` `RTMPose-S` 单人 `~30 FPS` / 同进程双席 `~16 FPS`、首次双人切换 `69.5 ms`、总内存 `~235 MB`）、`CPU 0-1` 采集渲染域与 `CPU 2-3` 推理域物理隔离已上线；
  - 3:4 整数像素网格死区锁死 ROI 锚定、分级施密特置信度滞回、跨中线单人去重与同向运动学滤波（静止 `0.0 px` 零周期跳格、主动挥手 `~10.8 ms` 等效相位延迟）及片上温度/主频/内存/功率全维遥测已接入。
- **初步构想与可选参考思路（仅供参考，具体方案由负责同学结合调研自主确定）**：
  - *边缘端整机功耗与温升实测*：可在树莓派 5 实机测量连续满载 15 分钟下的整机运行功率（瓦）、能效比（`FPS/W`）、内存峰值与核心温升曲线。
  - *多乘员姿态与检测推理进一步优化*：可围绕 `engine/local_infer.py` 与 `engine/accel_backends.py` 探索双席并发下的特征复用、属性动态隔帧策略或输入尺度权衡。
  - *关键点精度与加速消融对比*：可配合测试组统计不同后端（`CPU 高精` vs `CPU 极速`）在 `PCK@0.2`、帧率与 `P95` 尾部延迟上的量化权衡表。
- **历次更新记录（每次更新内容）**：

  | 更新时间 | 阶段核心指标 | 提交记录 | 更新内容摘要 |
  | :--- | :--- | :--- | :--- |
  | `2026-12-16 18:20` | `4.77 W · 5.75 FPS/W` | 最新主干 | 接入树莓派 5 板载 `DA9091` PMIC 12 路轨实时功率与 `FPS/W` 能效仪表（`Cores 0-1` 异步采样零阻塞），完成 `/dev/v4l/by-id` USB 相机永久防漂移寻址 |
  | `2026-12-10 19:34` | `双人冷切 69.5 ms (-98%)` | [`83016f3`](https://github.com/white-0216/cabin-detection/commit/83016f3) | 树莓派实测切换为主进程双线程串行姿态推理，消除 `fork+OpenMP` 首帧 `4.14 s` 超时并省内存 `21~102 MB` |
  | `2026-12-10 16:54` | `快挥急停 2 帧收敛` | [`7e892a8`](https://github.com/white-0216/cabin-detection/commit/7e892a8) | 补充手腕快挥急停双帧确认吸附、左右腕独立离盘计时与 V4L2 句柄关闭屏障保护 |
  | `2026-12-10 16:07` | `静止跳变 0.0 px (-93%)` | [`ffb5b78`](https://github.com/white-0216/cabin-detection/commit/ffb5b78) | 引入 `3:4` 整数网格死区锁死 ROI 与分级施密特置信度滞回，根除每 10 帧重检周期跳格与遮挡腕飞点 |
  | `2026-12-10 15:30` | `单人 29.8 FPS · 54°C` | [`fb36a06`](https://github.com/white-0216/cabin-detection/commit/fb36a06) | 落地 `libturbojpeg` 解码、`ncnn` NEON ROI 裁剪、`OMP_WAIT_POLICY=PASSIVE` 与四核物理分区隔离 |
  | `2026-12-09 18:03` | `采集滞后 <0.2 ms` | [`ad753d9`](https://github.com/white-0216/cabin-detection/commit/ad753d9) | 用 Linux 原生 V4L2 `ioctl+mmap` 双缓冲替代 FFmpeg 管道，消除 `33.3 ms` 帧尾等待延迟 |
  | `2026-12-09 17:12` | `四路线热切换 + SSE` | [`8d7846c`](https://github.com/white-0216/cabin-detection/commit/8d7846c) | 上线 ARMv8.2 FP16 高精/极速与 V3D Vulkan 异构多后端热切换、SSE 实时推送及实测平均帧率统计 |
  | `2026-12-09 16:00` | `单人跨中线零重影` | [`09807e8`](https://github.com/white-0216/cabin-detection/commit/09807e8) | 完成跨中线同人碎框合并与上半身解剖几何门控，消除近景单人双框假人与椅背误检 |
  | `2026-12-08 18:00` | `228 ms · 188 MB` | 基线初始化 | 打通树莓派本机摄像头零重编码实时流与车载硬件遥测初始基线 |

- **本地运行参考**：
  ```bash
  # 免树莓派运行离线接口与回归单测
  python -m unittest discover -s tests -v
  # 树莓派实机可访问 http://192.168.137.42:18768/ 查看实时耗时、FPS 与温度
  ```

---

<a id="module-02"></a>
### 02 · 测试与评价指标

- **成员互动与进度登记**：[💬 进入 02 板块 GitHub 交流专帖（#27，可直接评论同步数据与讨论）](https://github.com/white-0216/cabin-detection/issues/27) · [📊 填写进展登记表单](https://github.com/white-0216/cabin-detection/issues/new?template=01-progress-update.yml)
- **相关代码目录**：[`engine/metrics_eval.py`](./engine/metrics_eval.py)、[`data/eval/`](./data/eval/)、[`../docs/validation/`](../docs/validation/)（特性分支可参考：`feat/eval-metrics-xxx`）
- **目前已打通的基础能力**：
  - 内置 5 段车内正视广角基准片库及示例真值文件（`data/eval/*_gt.json`），支持十二项核心指标自动核算与 `CSV` 导出；
  - 沉淀树莓派 5 CPU FP16 与 V3D Vulkan GPU 精度/延迟实测对比报告（[`../docs/validation/pi-inference-comparison.md`](../docs/validation/pi-inference-comparison.md)）；
  - 建立防冗余工程开发测试规范，覆盖离线单测与浏览器端到端回归，网页端免硬件 MP4 上传与区间真值打标已就绪。

#### 如何复核十二项指标

在「研发协作与评测台 → 真值打标与十二项指标核算」选择片段。也可打开 `/?mode=eval` 直达评测台。树莓派的默认车载页面仍保留回放与实时采集，公网访问仍需验证。按实际座位选择在座状态、安全带、年龄段和性别，无法确认的分类选「不参与统计」。座位与属性标签作用于整段，状态变化时请先分段。抬手标注保留播放帧的毫秒时间。每个区间含起点、排除终点，可首尾相接，不能重复或重叠。主驾为空座时不能标注抬手。保存后重算当前片段。切换「已标注片段汇总」只读取已保存的真值，表单仍编辑所选片段。

| 评测项 | 计算与复核方法 |
| --- | --- |
| 1. 前排座位占用识别 | 每帧每席计一次。检出数 / 真实在座数，空座误报数 / 真实空座数。可展开主副驾明细。 |
| 2. 乘员属性准确率 | 已检出的在座乘员按年龄段、性别分别计数，仅统计真值和输出都有效的属性。总判对数 / 参评属性数。旧真值缺少副驾属性时不计该项。 |
| 3–5. 安全带三态准确率、Macro-F1、仅腰带误判为规范系好率 | 对已检出且真值有效的在座样本，按真值行、预测列累加。未输出单列计错。准确率为对角线之和 / 总数。每类 F1 为 2 × 对角格 /（行和 + 对应预测列和）。三类真值齐全时求等权平均。仅腰带行的规范系好格 / 该行总数即特定误判率。 |
| 6–7. 投票抑抖率、骨架跳变抑制率 | 1 − 处理后 / 处理前。安全带按片段、座位独立统计翻转次数，跳过未知，跨片不连接。骨架取回放记录的像素跳变量，汇总显示各片有效抑制率范围。 |
| 8–9. 危险手势事件召回率、精确率 | 预测告警起点落在标注区间 [起点, 终点) 内按时间顺序一对一匹配。命中数分别除以标注数、预测数。重复触发降低精确率。 |
| 10. 时间交并比 | 真值两端各扩 0.05 秒后按帧求交集 / 并集。汇总先累计帧数，长事件影响更大。 |
| 11. 常态误触发频率 | 主驾在座时，真值区间外新告警数 / 正常分钟数。正常时长扣除所有真值区间的并集。 |
| 12. 首次告警延迟 | 沿用重叠口径。每个有重叠告警的真值区间，取首个重叠告警起点减标注起点，负值记零，按有效区间求均值。 |

单片接口 `GET /api/eval/clip/{id}` 返回真值版本 `gt_revision`。网页保存时将该版本随标注一起提交到同一路径（`POST`）。若其他页面已更新该片段，服务端返回 `409` 并保留已保存的版本，请重新选择片段并核对后再编辑。兼容旧客户端时，未携带版本的提交不执行冲突检查。

分母为零显示「—」。汇总使用 `GET /api/eval/summary`。导出 `/api/eval/export.csv` 保留原有列，追加分项计数、混淆矩阵及分类指标。末行 `summary` 仅含有真值的非空片段（含已标注上传视频），自行汇总时请排除此行，避免重复计数。

**复核示例**　使用提交 `6d34482` 的五段预置回放与随附标注，未重新运行模型。1,670 帧中有 1,682 个有效安全带座位帧，准确率 97.50%（1,640/1,682），Macro-F1 93.64%，仅腰带误判为规范系好 0/87。三次抬手对应三次告警，正常在座时长仅 25.3 秒。副驾属性未标注。可在仓库根目录运行 `python -m unittest discover -s cabin-platform/tests -v` 复核。上述数据仅描述这五段样例。

- **初步构想与可选参考思路（仅供参考，具体方案由负责同学结合调研自主确定）**：
  - *完善指标体系定义*：可结合行业标准（如 Euro NCAP、GB 47955）与课程要求调研，对下方初步构想的六类指标进行筛选、修订或补充（例如补充`mAP@0.5`、`PCK@0.2` 等脚本）。
  - *构建边界场景测试集*：可按需收集或拍摄强逆光、夜间红外、戴墨镜/口罩、冬衣与安全带同色遮挡等边界视频片段，通过平台上传打标分析鲁棒性。
  - *消融与对比实验分析*：可围绕滑窗投票/骨骼防抖前后、或推理加速前后的指标变化整理实验对照数据。
- **历次更新记录（每次更新内容）**：

  | 更新时间 | 阶段核心指标 | 提交记录 | 更新内容摘要 |
  | :--- | :--- | :--- | :--- |
  | `2026-12-10 20:03` | `10 项 Edge 回归全绿` | [`3b05691`](https://github.com/white-0216/cabin-detection/commit/3b05691) | 新增跨位数耗时/帧率跳变下前端遥测徽标 `0.00 px` 屏幕坐标锁定无头浏览器回归断言 |
  | `2026-12-10 16:54` | `34 项 Python 单测通过` | [`7e892a8`](https://github.com/white-0216/cabin-detection/commit/7e892a8) | 补充 V4L2 `mmap` 关闭竞态、截断 EXIF 丢弃、双视口左右臂告警高亮与手腕阶跃收敛单测 |
  | `2026-12-10 16:07` | `抗抖与周期防跳单测` | [`ffb5b78`](https://github.com/white-0216/cabin-detection/commit/ffb5b78) | 新增 ROI 周期重检零漂移、施密特滞回抗闪烁与 `125 px` 跨体伪峰拦截量化回归用例 |
  | `2026-12-09 17:18` | `CPU vs GPU 评测归档` | [`41da261`](https://github.com/white-0216/cabin-detection/commit/41da261) | 在 `docs/validation/` 归档树莓派 5 CPU FP16 与 VideoCore VII Vulkan 精度及帧率实验报告 |
  | `2026-12-09 10:30` | `统一 check.py 门禁` | [`53b18bb`](https://github.com/white-0216/cabin-detection/commit/53b18bb) | 制定开发与测试防冗余治理规范（`docs/development.md`），收口根级 `scripts/check.py` 门禁 |
  | `2026-12-09 09:20` | `六类产品级指标表` | [`fb2dfe4`](https://github.com/white-0216/cabin-detection/commit/fb2dfe4) | 补充六类产品级评价指标初步构想参考表，对齐网页评测台与仓库文档展示 |
  | `2026-12-08 18:00` | `10 项指标自动核算` | 基线初始化 | 上线骨架防抖抑制率、时间交并比 `tIoU` 与常态误报率 `FAR` 自动核算基线 |

#### 附：六类评价指标初步构想表（仅作起步参考思路，可按调研结果自由修改）

> 以下六类指标只是抛砖引玉的初步框架，负责同学可根据实际文献调研与实验侧重点自由裁剪、调整口径或替换。

<table>
  <thead>
    <tr>
      <th align="left">类别（初步构想）</th>
      <th align="left">候选评价指标</th>
      <th align="left">口径说明与参考对标思路</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><strong>第一类：感知检出与细粒度分类精度</strong><br/>（对应“看得准不准”，对标检索命中率与问答正确率）</td>
      <td><strong>前排乘员检出率（召回率）与目标检测平均精度（<code>mAP@0.5</code>）</strong></td>
      <td>有人入座时不漏检、左右主副驾席位不串位的比例。</td>
    </tr>
    <tr>
      <td><strong>安全带三态分类准确率（及宏平均 <code>F1</code>）</strong></td>
      <td>重点考察能否区分普通二分类做不到的「规范斜挎系好 / 未系安全带 / 仅系腰带违规误用」。</td>
    </tr>
    <tr>
      <td><strong>乘员属性识别准确率</strong></td>
      <td>年龄段三分类与性别二分类在连续视频轨迹下的准确率。</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>第二类：姿态关键点精度与时序稳定性</strong><br/>（针对视频流姿态估计的公认特色指标）</td>
      <td><strong>躯干关键点正确率（<code>PCK@0.2</code>）</strong></td>
      <td>肩、肘、腕、面部关键点落在归一化躯干尺度误差阈值内的比例（也可用于验证轻量化/加速前后的精度掉点）。</td>
    </tr>
    <tr>
      <td><strong>时序跳变 / 抖动抑制率（<code>%</code>）</strong></td>
      <td>量化工程平滑价值——包括安全带滑窗投票前后的单帧状态翻转下降比例、刚性颈椎生物力学滤波前后的头部/骨架帧间像素抖动下降比例。</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>第三类：危险行为事件检出与时间响应</strong><br/>（欧洲新车安全评鉴协会 Euro NCAP 分心监测核心指标）</td>
      <td><strong>危险事件级召回率（<code>%</code>）与时间区间交并比（<code>tIoU</code>）</strong></td>
      <td>主驾持续离盘/抬手扶头（<code>&gt; 0.25s</code>）不按单帧算，而是按“整段危险事件”算命中率，以及预测告警起止时间与真实危险起止时间的重合度。</td>
    </tr>
    <tr>
      <td><strong>首次告警触发响应延迟（毫秒）</strong></td>
      <td>从危险离盘动作发生到系统发出告警状态的时间差。</td>
    </tr>
    <tr>
      <td rowspan="3"><strong>第四类：负样本静默能力与边界鲁棒性</strong><br/>（直接对标检索增强生成的「拒答准确率」与「幻觉率」）</td>
      <td><strong>空座误报率（<code>%</code>，对标“拒答准确率”）</strong></td>
      <td>前排空皮椅纹理或仅有后排乘客走动干扰时，系统保持 <code>0 / 2</code> 静默不乱框的能力（越接近 <code>0%</code> 越好）。</td>
    </tr>
    <tr>
      <td><strong>常态驾驶误触发频率（次/分钟，对标“幻觉率”）</strong></td>
      <td>正常双手握盘、换挡或短暂挠头 <code>&lt; 0.25s</code> 时，系统误报危险手势告警的频率（车载产品尤为看重此项，误报高驾驶员就会关掉系统）。</td>
    </tr>
    <tr>
      <td><strong>复杂边界保持率</strong></td>
      <td>在强逆光、红外夜间模式、佩戴墨镜/口罩等局部遮挡场景下的指标保持度。</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>第五类：边缘端实时性能与硬件能效</strong><br/>（直接回应《课程安排》第 5 页“帧率、延迟、功耗”硬指标）</td>
      <td><strong>端到端吞吐帧率（<code>FPS</code>）与单帧平均 / <code>P95</code> 尾部延迟（毫秒）</strong></td>
      <td>区分“纯模型推理耗时”与“含采集解码+后处理状态机的端到端帧率”。</td>
    </tr>
    <tr>
      <td><strong>嵌入式资源与功耗指标</strong></td>
      <td>树莓派 5 满载整机运行功率（瓦）、能效比（每瓦特帧率 <code>FPS/W</code>）、内存峰值占用（兆字节）及连续运行 15 分钟核心温升（验证是否会过热降频）。</td>
    </tr>
    <tr>
      <td rowspan="2"><strong>第六类（供大模型板块选用）：大模型介入研判指标</strong><br/>（原汁原味对标大模型指标）</td>
      <td><strong>遥测证据一致性（<code>%</code>）</strong></td>
      <td>生成的播报话术与底层上报的座位/安全带/离盘信号是否 <code>100%</code> 吻合。</td>
    </tr>
    <tr>
      <td><strong>越界幻觉率（<code>%</code>）、平稳态静默不打扰率（<code>%</code>）及响应/切换耗时（毫秒）</strong></td>
      <td>统计编造未上报险情的越界幻觉比例、常态不打扰比例，以及云端首字响应时间 / 断网本地兜底切换耗时（毫秒）。</td>
    </tr>
  </tbody>
</table>

- **本地运行参考**：
  ```bash
  python server.py --host 127.0.0.1 --port 18768 --local-open
  # 打开 http://127.0.0.1:18768/ -> 顶部切换至「研发协作与评测台」即可免树莓派上传视频、打标与导出 CSV
  ```

---

<a id="module-03"></a>
### 03 · 大模型态势介入

**成员 C 联调（Ref #28）**　统一模式提供自由提问、多轮追问、历史复盘、AI 解读与耗时统计。告警先由本地规则判定。启用模型后，解读和问答仍需通过本地事实校验。未配置、超时或校验失败时保留本地结果。

**答辩建议**　车载屏和六模型运行在树莓派本机，断网也能演示录像、摄像头、告警和已采集事件的本地复盘。切换到暂停定格后仍能复盘此前事件，重新开始采集时才清空。系统仅记录主驾抬手。副驾抬手不参与推断，未系与仅系腰带按席位分开统计。

**演示入口**　网页从顶部、车载屏从底部进入「AI 问答与复盘」。打开时先显示本地摘要。已配置共享模型时，「本页云模型」可在本地规则和共享模型之间切换，无需刷新。关闭后本页不再向模型发起新请求，已经发出的请求仍可能计费。刷新后恢复服务端默认配置。使用个人密钥时，先清除个人连接再切回共享模型。

- **视频回放**　播放到告警处，打开助手。点击「AI 解读」解释当前仍在持续的告警，点击带时间的记录可回看对应画面。没有当前告警时保留本地摘要。
- **车载屏实时演示**　点击「实时摄像头推理」，在「AI 问答与复盘」将「新告警自动解读」选为「仅 1 次」，关闭面板后再触发新的抬手或安全带告警。选择「暂停定格」后可复盘此前记录。
- **计费范围**　自动解读默认关闭。一次解读在自动切换服务商时最多发出两次请求。手动问答和 AI 解读不占自动解读次数。关闭云模型或切换凭据时自动解读归零。

**临时使用个人密钥**　从「问答与复盘 → 模型连接与个人密钥」选择服务，再输入该服务对应的密钥。个人密钥只会发给当前站点后端，由它按选择请求下表中的固定服务。输入前请确认你信任该站点。仅支持设备本机的 `http://127.0.0.1:18768/` 或经本站 HTTPS 反向代理登录的页面。局域网明文 HTTP 不提供输入框。更新公网代码时也需更新 `deploy/nginx-site.conf` 中的 `/api/copilot/session` 路由并校验配置。

| 选择 | 推理服务 | 模型 |
| --- | --- | --- |
| 百炼 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen3.7-flash` |
| CPA | `https://api.twzz.top/v1` | `gpt-6-luna` |

密钥只在服务端内存暂存 15 分钟，页面只保留临时会话标识。点击「清除并转为本地」会停用本页云调用。刷新页面后恢复服务端默认配置。不要把密钥输入问答框。切换服务商必须手动选择，不会自动转发密钥。设置成功只表示配置已保存，模型实际调用成功以回答来源及校验状态为准。

**服务端总额**　每个数据目录默认最多发起 10 次模型请求，所有标签页、用户和服务商共用。`CABIN_LLM_MAX_REQUESTS=0` 完全关闭请求。计数由 `data/llm-budget.sqlite3` 保存，重启和清空页面统计均不会归零。如需追加 3 次，在当前累计上限基础上将 10 调整为 13 并重启。失败和超时也占一次，纯本地解析不计。设置 `CABIN_LLM_MAX_REQUESTS=unlimited` 会取消累计次数上限，所有已登录用户可消耗共享密钥的额度。此时不写入本地计数，恢复数字上限后沿用原计数。金额和并发上限由供应商侧管理。页面自动解读默认关闭，启用后仍受总额限制。

**设备重启**　车载端可在运行服务的账号下使用权限为 `0700` 的 `~/.config/cabin-platform/` 目录，两家服务的密钥分别写入仅本人可读写的 `0600` 环境文件，在用户级 systemd 服务中以 `EnvironmentFile=-%h/.config/cabin-platform/文件名` 引入。启用用户服务与开机驻留。密钥文件保持在仓库、前端资源和导出目录之外。若服务商凭据缺失，仍可用本地规则与复盘。

**笔记本共享上网**　网线只负责连接电脑和树莓派，电脑需另外提供转发。若现场需要云模型，可按以下步骤操作。

1. 笔记本先连通外网。在 Windows 上运行 `ncpa.cpl`，打开上网网卡的属性，在「共享」中允许其他用户使用此连接，选择接树莓派的「以太网」。共享可能重置有线网卡的地址，请先记下原配置，尤其是已有多个静态地址时。
2. 用 `ipconfig` 核实有线网卡地址。下例限于共享网关为 `192.168.137.1`、树莓派 `eth0` 为 `192.168.137.42/24` 且没有现存默认路由的场景。先在树莓派临时设置，保留原有 Wi-Fi 热点和直连地址。
   ```bash
   sudo nmcli device modify eth0 ipv4.gateway 192.168.137.1 ipv4.dns 192.168.137.1
   ip route show default
   getent hosts api.twzz.top
   timedatectl show -p NTPSynchronized
   curl --max-time 8 -sS -o /dev/null -w '%{http_code}\n' https://api.twzz.top/v1/models
   ```
3. 未带密钥返回 401 表示已到达鉴权端点。若时间明显不对，先检查网络校时，保留 HTTPS 证书校验。未验证前不要持久修改网络。重新激活原网络连接即可撤销临时设置，操作会短暂中断 SSH。也可改用手机 USB 网络共享或单独的移动网络网卡。
4. 如果现场网络不可用，在树莓派触屏使用本地规则。远程打开树莓派页面时，云请求仍由树莓派发出，单靠电脑浏览器联网无法替代树莓派的出口。

**服务端预配置（可选）**　在已安装平台依赖的树莓派上，从仓库根目录用 Bash 运行下列命令。首次离线验收直接回车。要测试百炼北京地域 Qwen3.7-Flash，经授权后在隐藏提示处输入测试专用密钥。退出服务后子 Shell 自动结束。

```bash
(
  set +x
  export CABIN_DEMO_MODE=unified CABIN_LLM_PROVIDER=qwen
  export CABIN_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
  export CABIN_LLM_MODEL=qwen3.7-flash
  unset CABIN_LLM_API_KEY
  read -rs -p 'API Key (Enter for offline): ' CABIN_LLM_API_KEY || exit 1
  echo
  export CABIN_LLM_API_KEY
  python3.11 cabin-platform/server.py --host 127.0.0.1 --port 18768 --local-open
)
```

服务端预设 CPA 时使用 `CABIN_LLM_PROVIDER=cpa`、`CABIN_CPA_BASE_URL=https://api.twzz.top/v1`、`CABIN_CPA_MODEL=gpt-6-luna`，通过隐藏输入设置 `CABIN_CPA_API_KEY`，无需填写百炼密钥。服务端预设的其他兼容地址也需要使用 HTTPS，本机回环联调允许 HTTP。个人密钥始终只发往上表的固定服务。

**千问优先，CPA 备用**　使用上面的千问默认配置，另设 `CABIN_LLM_FALLBACK_PROVIDER=cpa` 和独立的 `CABIN_CPA_BASE_URL`、`CABIN_CPA_MODEL`、`CABIN_CPA_API_KEY`。此模式下，千问网络异常、鉴权或限流失败、服务错误、回答未通过校验时，同一问题及相关检测事实最多转交 CPA 一次。两次请求分别占用总额。遇到 401、402、403 或 429 时，接下来 60 秒内直接使用 CPA，之后恢复千问优先。双端均失败时保留本地结果。个人密钥、离线模式、隐私拦截、本机繁忙和总额耗尽均不会触发切换。

1. 在本机打开 http://127.0.0.1:18768/ ，进入「问答与复盘」。离线选择「并发示例」，问“主驾抬手几次？”，应为 3 次。追问“中间有没有停过？”，应有间隔。示例不作为相机实测证据。
2. 真机联调切回当前画面，检查双席状态、事件时刻、回答来源与耗时。分别测试问答、追问和 AI 解读。新告警自动解读需要单独开启。仅配置成功或本地回退不能算模型成功。结束后导出脱敏统计，停止采集并按 Ctrl+C 退出。
3. 云端请求可能包含问题、话题及脱敏状态和近期事件。只用获准数据，不输入个人信息或凭据。不要将密钥放入代码、截图、日志或 PR。

- **成员互动与进度登记**：[💬 进入 03 板块 GitHub 交流专帖（#28，可直接评论同步数据与讨论）](https://github.com/white-0216/cabin-detection/issues/28) · [📊 填写进展登记表单](https://github.com/white-0216/cabin-detection/issues/new?template=01-progress-update.yml)
- **相关代码目录**：[`engine/llm_copilot.py`](./engine/llm_copilot.py)（消费接口 `POST /api/copilot/analyze`，特性分支可参考：`feat/llm-copilot-xxx`）
- **目前已打通的基础能力**：
  - 前端已支持组装前排结构化遥测（主副驾在位、安全带三态、离盘手势、年龄性别、脊柱倾角及近期告警事件）发送至 `analyze_cockpit_context(payload)`，并在实时 SSE 流发生入座、安全带变化或离盘告警跃迁时自动触发；
  - 无 API 密钥或断网超时下的本地毫秒级规则兜底（`< 2 ms`）已就绪，并预留了 OpenAI 兼容环境变量入口（`CABIN_LLM_API_KEY`、`CABIN_LLM_BASE_URL`、`CABIN_LLM_MODEL`）。
- **初步构想与可选参考思路（仅供参考，具体方案由负责同学结合调研自主确定）**：
  - *大模型接入与提示词探索*：可在 `engine/llm_copilot.py` 中尝试接入云端或本地端侧模型，自主设计 Prompt 与输出结构，提高播报话术与底层遥测信号的契合度。
  - *触发节流与个性化关怀策略*：可探索状态跃迁触发、冷却节流或结合乘员属性（儿童/成人、主副驾、持续时长）的差异化语音劝导方案。
  - *研判效果评估*：可参考上表第六类指标（如遥测证据一致性、越界幻觉率、静默不打扰率、首字延迟与断网兜底切换耗时等，也可按调研自行定义指标）开展对比测试。
- **历次更新记录（每次更新内容）**：

  | 更新时间 | 阶段核心指标 | 提交记录 | 更新内容摘要 |
  | :--- | :--- | :--- | :--- |
  | `2026-12-09 16:22` | `跃迁 0ms 触发 + 36 帧节流` | [`aa6cdfa`](https://github.com/white-0216/cabin-detection/commit/aa6cdfa) | 优化实时流主动关怀触发策略：风险状态跃迁即时研判，稳态改为每 36 帧低频保活避免争抢推理算力 |
  | `2026-12-08 18:00` | `本地兜底 <2 ms` | 基线初始化 | 确立 `/api/copilot/analyze` 遥测输入契约与分级主动语音播报基线 |

- **本地运行参考**：
  ```bash
  python server.py --host 127.0.0.1 --port 18768 --local-open
  # 打开演示台点击底部「刷新当前帧研判」或切换片段即可联调返回结果
  ```

---

<a id="module-04"></a>
### 04 · 前端视觉与交互

- **成员互动与进度登记**：[💬 进入 04 板块 GitHub 交流专帖（#29，可直接评论同步数据与讨论）](https://github.com/white-0216/cabin-detection/issues/29) · [📊 填写进展登记表单](https://github.com/white-0216/cabin-detection/issues/new?template=01-progress-update.yml)
- **相关代码目录**：[`web/index.html`](./web/index.html)、[`web/js/app.js`](./web/js/app.js)、[`web/js/stage.js`](./web/js/stage.js)、[`web/js/twin.js`](./web/js/twin.js)、[`web/styles/cockpit.css`](./web/styles/cockpit.css)（特性分支可参考：`feat/ui-cockpit-xxx`）
- **目前已打通的基础能力**：
  - 「座舱感知演示台」与「研发协作与评测台」一级分屏及公网滑块拼图防扫门禁已上线；
  - 左视口光学实景 AR 全躯干骨骼叠加 + 右视口前排双席数字孪生姿态舱（鼻眼刚体三角头环、连续融合防抖骨骼、单/双手离盘双视口标红告警、三态发光安全带）已跑通；
  - 树莓派车载触控大屏纯净终端模式（`--car-screen` / `/?mode=car`）、SSE VSync 单槽合帧渲染及「感知时序定位 / 边缘硬件遥测条」等宽定槽位防抖对齐已上线。
- **初步构想与可选参考思路（仅供参考，具体方案由负责同学结合调研自主确定）**：
  - *多模态语音播报与交互反馈*：例如可尝试结合浏览器 `Web Speech API` 实现主动关怀话术真人语音播报、静音开关或分级告警动效。
  - *可视化可解释性增强*：例如尝试增加“防抖滤波前 vs 滤波后骨骼对比开关”或更直观的现场答辩演示交互方式。
  - *多终端与车载触控体验优化*：可针对桌面端与 `1280×800` 车载触控屏进一步打磨视觉细节与交互流畅度（修改静态脚本后同步更新 `web/index.html` 中 `?v=` 版本号即可生效）。
- **历次更新记录（每次更新内容）**：

  | 更新时间 | 阶段核心指标 | 提交记录 | 更新内容摘要 |
  | :--- | :--- | :--- | :--- |
  | `2026-12-16 18:20` | `W · FPS/W 实时仪表` | 最新主干 | 车载屏与网页端新增板载实时功率（`W`）与能效比（`FPS/W`）定宽槽位仪表及右上角设备功率状态显示，`1280×800` 一屏零溢出 |
  | `2026-12-10 20:03` | `定宽槽位 0.00 px 零抖动` | [`3b05691`](https://github.com/white-0216/cabin-detection/commit/3b05691) | 为感知时序定位与硬件遥测条引入等宽右对齐定宽槽位（`.num-slot`），彻底消除耗时位数跳变引发的 `CPU 高精` 抖动 |
  | `2026-12-10 19:34` | `SSE 故障合并自愈` | [`83016f3`](https://github.com/white-0216/cabin-detection/commit/83016f3) | 优化 SSE 连续错误事件单槽合并渲染，收到下一帧有效推理后自动清除断线横幅恢复跟手画面 |
  | `2026-12-10 16:07` | `双视口鼻眼刚体 + 躯干融合` | [`ffb5b78`](https://github.com/white-0216/cabin-detection/commit/ffb5b78) | 头环与颈部摆角锁定鼻+双眼刚体三角，腰髋与双肩躯干改为连续权重融合并锁稳孪生肩宽基准 |
  | `2026-12-10 15:30` | `Kiosk 渲染减负 + CPU 绑核` | [`fb36a06`](https://github.com/white-0216/cabin-detection/commit/fb36a06) | 实时推流期间自动挂起后台 20Hz 环境呼吸重绘循环，配合车载屏浏览器 `CPU 0-1` 亲和隔离 |
  | `2026-12-10 14:58` | `实景完整上半身躯干补全` | [`a738d25`](https://github.com/white-0216/cabin-detection/commit/a738d25) | 近景遮挡腰髋时按双肩解剖几何自动补全实景 AR 躯干梯形与脊柱中轴，并拦截车载屏 F1 离线帮助弹窗 |
  | `2026-12-09 18:03` | `VSync 单槽合帧渲染` | [`ad753d9`](https://github.com/white-0216/cabin-detection/commit/ad753d9) | 前端 SSE 引入 `requestAnimationFrame` 单槽最新帧合并与多后端一键切换胶囊，消除画面滞后积压 |
  | `2026-12-09 17:44` | `单/双手离盘双视口标红` | [`ab8b358`](https://github.com/white-0216/cabin-detection/commit/ab8b358) | 支持主驾单手与双手同时抬起离盘识别，左右视口对应单臂或双臂同步变红并叠加手腕脉冲告警圈 |
  | `2026-12-09 09:50` | `滑块拼图防扫门禁` | [`80c3eb5`](https://github.com/white-0216/cabin-detection/commit/80c3eb5) | 上线公网西电吉祥物缺失块拖动拼图防扫安全验证与合并单元格金色分割线六维指标参考表 |
  | `2026-12-08 18:00` | `1280×800 零裁切` | 基线初始化 | 完成树莓派车载纯净终端模式与四板块切换极简协作界面 |
- **本地运行参考**：
  ```bash
  node --check web/js/app.js
  python server.py --host 127.0.0.1 --port 18768 --local-open
  # 桌面视图：http://127.0.0.1:18768/  |  车载屏预览：http://127.0.0.1:18768/?mode=car
  ```

---

## 三、内置基准集基线快照附录

五段内置正视基准片库的场景说明与早期十项指标基线数据，可参考附录：[研发协作分工与六维评价指标方案.md](./研发协作分工与六维评价指标方案.md)。工程开发与测试防冗余规范统一见仓库 [docs/development.md](../docs/development.md)。
