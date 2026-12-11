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

## 二、四大板块代码领地与初步构想参考（零合并冲突架构）

> **重要说明**：以下四个板块列出的研究切入点与六类评价指标均属于**初步构想**，仅用于为大家提供起步参考思路，**并非固定或硬性任务要求**。实际推进中，各板块同学完全可以根据自己的文献调研、行业方案对比与实验结果自主拟定路线，自由修改或增删具体方案与指标。

`server.py` 与 `engine/contract.py` 已解耦为公共宿主底座，四个协作板块日常仅需在各自代码目录内迭代，并行提交 Pull Request 互不冲突：

| 协作板块 | 建议代码目录与文件 | 初步思路参考跳转 |
| :--- | :--- | :--- |
| **01 · 树莓派帧率与功耗** | [`engine/local_infer.py`](./engine/local_infer.py)、[`engine/accel_backends.py`](./engine/accel_backends.py)、[`engine/pi_bridge.py`](./engine/pi_bridge.py) | [查看 01 板块初步思路 ↓](#module-01) |
| **02 · 测试与评价指标** | [`engine/metrics_eval.py`](./engine/metrics_eval.py)、[`data/eval/`](./data/eval/)、[`../docs/validation/`](../docs/validation/) | [查看 02 板块初步思路与六类指标构想表 ↓](#module-02) |
| **03 · 大模型态势介入** | [`engine/llm_copilot.py`](./engine/llm_copilot.py) | [查看 03 板块初步思路 ↓](#module-03) |
| **04 · 前端视觉与交互** | [`web/index.html`](./web/index.html)、[`web/js/`](./web/js/)、[`web/styles/cockpit.css`](./web/styles/cockpit.css) | [查看 04 板块初步思路 ↓](#module-04) |

---

<a id="module-01"></a>
### 01 · 树莓派帧率与功耗

- **相关代码目录**：[`engine/local_infer.py`](./engine/local_infer.py)、[`engine/accel_backends.py`](./engine/accel_backends.py)、[`engine/pi_bridge.py`](./engine/pi_bridge.py)、[`deploy/`](./deploy/)（特性分支可参考：`feat/pi-fps-xxx`）
- **目前已打通的基础能力**：
  - 树莓派 5 本机 `/dev/video0` Linux 原生 `V4L2 ioctl + mmap` 双缓冲零拷贝直采（`< 0.2 ms` 帧缓冲滞后）、`libturbojpeg` NEON SIMD 硬解与严格主机公钥网线直连抓拍已跑通；
  - Cortex-A76 ARMv8.2 原生 FP16 多后端热切换（`CPU 高精` `RTMPose-S` 单人 `~30 FPS` / 同进程双席 `~16 FPS`、首次双人切换 `69.5 ms`、总内存 `~235 MB`）、`CPU 0-1` 采集渲染域与 `CPU 2-3` 推理域物理隔离已上线；
  - 3:4 整数像素网格死区锁死 ROI 锚定、分级施密特置信度滞回、跨中线单人去重与同向运动学滤波（静止 `0.0 px` 零周期跳格、主动挥手 `~10.8 ms` 等效相位延迟）及片上温度/主频/内存遥测已接入。
- **初步构想与可选参考思路（仅供参考，具体方案由负责同学结合调研自主确定）**：
  - *连续流推理提速探索*：例如围绕 `SixModelCabinEngine.infer_single_jpeg()` 尝试人脸/年龄/性别等低频变化属性的隔帧缓存、ROI 复用或 ONNX Runtime 线程亲和度调优，观察端到端帧率（`FPS`）与 `P95` 尾部延迟的变化。
  - *轻量化与精度权衡对比*：可结合文献调研尝试不同输入分辨率或更轻量模型配置，对比提速收益与关键点/检出精度保持情况。
  - *边缘端功耗与温升实测*：可在树莓派 5 实机测试连续运行下的整机功率（瓦）、能效比（`FPS/W`）、内存峰值与 15 分钟温升表现。
- **本地运行参考**：
  ```bash
  # 免树莓派运行离线接口与回归单测
  python -m unittest discover -s tests -v
  # 树莓派实机可访问 http://192.168.137.42:18768/ 查看实时耗时、FPS 与温度
  ```

---

<a id="module-02"></a>
### 02 · 测试与评价指标

- **相关代码目录**：[`engine/metrics_eval.py`](./engine/metrics_eval.py)、[`data/eval/`](./data/eval/)（特性分支可参考：`feat/eval-metrics-xxx`）
- **目前已打通的基础能力**：
  - 内置 5 段车内正视广角基准片库及示例真值文件（`data/eval/*_gt.json`）；
  - 网页端「免硬件视频上传推理」与时间轴区间打标已就绪，无需树莓派即可对 MP4 片段跑推理并核算指标；
  - `MetricsEvaluator` 已内置一套基础自动核算与 `CSV` 导出逻辑，可供直接复用、改造或扩展。
- **初步构想与可选参考思路（仅供参考，具体方案由负责同学结合调研自主确定）**：
  - *完善指标体系定义*：可结合行业标准（如 Euro NCAP、GB 47955）与课程要求调研，对下方初步构想的六类指标进行筛选、修订或补充（例如补充宏平均 `F1`、`mAP@0.5`、`PCK@0.2` 等脚本）。
  - *构建边界场景测试集*：可按需收集或拍摄强逆光、夜间红外、戴墨镜/口罩、冬衣与安全带同色遮挡等边界视频片段，通过平台上传打标分析鲁棒性。
  - *消融与对比实验分析*：可围绕滑窗投票/骨骼防抖前后、或推理加速前后的指标变化整理实验对照数据。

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

- **相关代码目录**：[`engine/llm_copilot.py`](./engine/llm_copilot.py)（消费接口 `POST /api/copilot/analyze`，特性分支可参考：`feat/llm-copilot-xxx`）
- **目前已打通的基础能力**：
  - 前端已支持组装前排结构化遥测（主副驾在位、安全带三态、离盘手势、年龄性别、脊柱倾角及近期告警事件）发送至 `analyze_cockpit_context(payload)`；
  - 无 API 密钥或断网超时下的本地毫秒级规则兜底（`< 2 ms`）已就绪，并预留了 OpenAI 兼容环境变量入口（`CABIN_LLM_API_KEY`、`CABIN_LLM_BASE_URL`、`CABIN_LLM_MODEL`）。
- **初步构想与可选参考思路（仅供参考，具体方案由负责同学结合调研自主确定）**：
  - *大模型接入与提示词探索*：可在 `engine/llm_copilot.py` 中尝试接入云端或本地端侧模型，自主设计 Prompt 与输出结构，提高播报话术与底层遥测信号的契合度。
  - *触发节流与个性化关怀策略*：可探索状态跃迁触发、冷却节流或结合乘员属性（儿童/成人、主副驾、持续时长）的差异化语音劝导方案。
  - *研判效果评估*：可参考上表第六类指标（如遥测证据一致性、越界幻觉率、静默不打扰率、首字延迟与断网兜底切换耗时等，也可按调研自行定义指标）开展对比测试。
- **本地运行参考**：
  ```bash
  python server.py --host 127.0.0.1 --port 18768 --local-open
  # 打开演示台点击底部「刷新当前帧研判」或切换片段即可联调返回结果
  ```

---

<a id="module-04"></a>
### 04 · 前端视觉与交互

- **相关代码目录**：[`web/index.html`](./web/index.html)、[`web/js/app.js`](./web/js/app.js)、[`web/js/stage.js`](./web/js/stage.js)、[`web/js/twin.js`](./web/js/twin.js)、[`web/styles/cockpit.css`](./web/styles/cockpit.css)（特性分支可参考：`feat/ui-cockpit-xxx`）
- **目前已打通的基础能力**：
  - 「座舱感知演示台」与「研发协作与评测台」一级分屏及公网滑块拼图防扫门禁已上线；
  - 左视口光学实景 AR 全躯干骨骼叠加 + 右视口前排双席数字孪生姿态舱（鼻眼刚体三角头环、连续融合防抖骨骼、单/双手离盘双视口标红告警、三态发光安全带）已跑通；
  - 树莓派车载触控大屏纯净终端模式（`--car-screen` / `/?mode=car`）、SSE VSync 单槽合帧渲染及「感知时序定位 / 边缘硬件遥测条」等宽定槽位防抖对齐已上线。
- **初步构想与可选参考思路（仅供参考，具体方案由负责同学结合调研自主确定）**：
  - *多模态语音播报与交互反馈*：例如可尝试结合浏览器 `Web Speech API` 实现主动关怀话术真人语音播报、静音开关或分级告警动效。
  - *可视化可解释性增强*：例如尝试增加“防抖滤波前 vs 滤波后骨骼对比开关”或更直观的现场答辩演示交互方式。
  - *多终端与车载触控体验优化*：可针对桌面端与 `1280×800` 车载触控屏进一步打磨视觉细节与交互流畅度（修改静态脚本后同步更新 `web/index.html` 中 `?v=` 版本号即可生效）。
- **本地运行参考**：
  ```bash
  node --check web/js/app.js
  python server.py --host 127.0.0.1 --port 18768 --local-open
  # 桌面视图：http://127.0.0.1:18768/  |  车载屏预览：http://127.0.0.1:18768/?mode=car
  ```

---

## 三、内置基准集基线快照附录

五段内置正视基准片库的场景说明与当前十项自动核算基线数据，可参考附录：[研发协作分工与六维评价指标方案.md](./研发协作分工与六维评价指标方案.md)。工程开发与测试防冗余规范统一见仓库 [docs/development.md](../docs/development.md)。
