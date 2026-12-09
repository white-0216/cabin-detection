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

## 二、四大板块专属代码领地与任务指南（零合并冲突架构）

`server.py` 与 `engine/contract.py` 已解耦为只读公共宿主底座，四个协作板块日常仅需修改各自领地文件，并行提交 Pull Request 互不冲突：

| 协作板块 | 专属负责目录与文件 | 快速跳转任务说明 |
| :--- | :--- | :--- |
| **01 · 树莓派帧率与功耗** | [`engine/local_infer.py`](./engine/local_infer.py)、[`engine/pi_bridge.py`](./engine/pi_bridge.py)、[`deploy/`](./deploy/) | [查看 01 板块任务指南 ↓](#module-01) |
| **02 · 测试与评价指标** | [`engine/metrics_eval.py`](./engine/metrics_eval.py)、[`data/eval/`](./data/eval/) | [查看 02 板块任务指南 ↓](#module-02) |
| **03 · 大模型态势介入** | [`engine/llm_copilot.py`](./engine/llm_copilot.py) | [查看 03 板块任务指南 ↓](#module-03) |
| **04 · 前端视觉与交互** | [`web/index.html`](./web/index.html)、[`web/js/`](./web/js/)、[`web/styles/cockpit.css`](./web/styles/cockpit.css) | [查看 04 板块任务指南 ↓](#module-04) |

---

<a id="module-01"></a>
### 01 · 树莓派帧率与功耗

- **专属修改文件**：[`engine/local_infer.py`](./engine/local_infer.py)、[`engine/pi_bridge.py`](./engine/pi_bridge.py)、[`deploy/`](./deploy/)（新建分支建议：`feat/pi-fps-xxx`）
- **目前已实现基线**：
  - 树莓派 5 本机 `/dev/video0` 常驻零重编码 MJPEG 拉帧（`LocalV4L2CameraStream`）与严格主机公钥网线直连抓拍已跑通；
  - 六模型 ONNX 单线程低内存推理（`SixModelCabinEngine`，峰值内存 `< 260 MB`）与前排空座置信度门控已上线；
  - 树莓派片上 CPU 核心温度、主频与进程 RSS 内存实时采集已接入底部硬件仪表条。
- **本板块负责同学需要做什么**：
  1. **连续流推理提速与延迟压降**：围绕 `engine/local_infer.py` 中的 `SixModelCabinEngine.infer_single_jpeg()`，优化人脸/年龄/性别等静态属性隔帧缓存策略、ROI 裁剪复用或 ONNX Runtime 算子线程亲和度参数，提升端到端连续帧率（`FPS`）并统计平均耗时与 `P95` 尾部延迟。
  2. **轻量化方案速度-精度权衡实验**：对比不同输入尺寸或轻量化检测/姿态配置下的帧率收益与关键点检出保持度（`PCK@0.2`），形成量化对比记录。
  3. **树莓派 5 整机功耗、能效比与 15 分钟温升实测**：在树莓派实机满载连续运行 15 分钟，记录整机输入功率（`W`）、能效比（`FPS/W`）、内存峰值（`MB`）及核心温升曲线（确认是否触发降频），将实测指标登记至协作看板。
- **本地自测与验证方式**：
  ```bash
  # 免树莓派运行离线接口与回归单测
  python -m unittest discover -s tests -v
  # 树莓派实机运行后，访问 http://192.168.137.42:18768/ 切至「实时摄像头推理」查看实时耗时、FPS 与温度
  ```

---

<a id="module-02"></a>
### 02 · 测试与评价指标

- **专属修改文件**：[`engine/metrics_eval.py`](./engine/metrics_eval.py)、[`data/eval/`](./data/eval/)（新建分支建议：`feat/eval-metrics-xxx`）
- **目前已实现基线**：
  - 内置 5 段车内正视广角基准片库及标准真值文件（`data/eval/*_gt.json`，检出率 `100%`、空座误报率 `0%`）；
  - 网页端「免硬件视频上传推理」与时间轴可视化区间真值打标已上线，无需树莓派即可评测任意 MP4 视频；
  - `MetricsEvaluator` 已实现 10 项核心指标（前排检出率、空座误报率、安全带三态准确率、属性准确率、安全带投票抑抖率、骨架防抖抑制率、危险事件召回率、时间交并比 `tIoU`、常态误报率 `FAR`、首次告警延迟 `TTA`）自动核算与一键导出 `CSV`。
- **本板块负责同学需要做什么**：
  1. **扩充复杂边界场景实测视频集**：采集或整理强逆光、夜间红外、佩戴墨镜/口罩、深色厚冬衣与同色系安全带重叠、后排乘员走动干扰等车内正视 MP4 测试片段（单文件 `<= 40 MB`），通过平台「免硬件视频上传推理」跑出逐帧结果。
  2. **真值标注与边界鲁棒性核算**：在「真值打标与十项指标核算」页签完成各边界片段的在位、三态系带、属性及危险离盘时间段标注，核算复杂场景相对于标准基准集的指标保持率（%）与常态驾驶误触发频率（`FAR`，次/分）。
  3. **消融实验与结题评测表汇总**：在 `engine/metrics_eval.py` 中按需扩展统计项，导出 `cabin_metrics_summary.csv`，整理“滑窗投票/骨骼防抖前后对比表”与“加速前后精度对照表”供结题答辩使用。
- **本地自测与验证方式**：
  ```bash
  # 本机启动平台（无需连接树莓派）
  python server.py --host 127.0.0.1 --port 18768 --local-open
  # 打开 http://127.0.0.1:18768/ -> 顶部切换至「研发协作与评测台」即可上传 MP4、打标重算并导出 CSV
  ```

---

<a id="module-03"></a>
### 03 · 大模型态势介入

- **专属修改文件**：[`engine/llm_copilot.py`](./engine/llm_copilot.py)（消费标准接口 `POST /api/copilot/analyze`，新建分支建议：`feat/llm-copilot-xxx`）
- **目前已实现基线**：
  - 前端已按风险状态跃迁自动组装前排结构化遥测（主副驾在位、安全带三态、离盘手势、年龄性别、脊柱倾角及近 3 秒告警事件摘要）发送至 `analyze_cockpit_context(payload)`；
  - 无 API 密钥或断网超时场景下的本地毫秒级规则引擎兜底（`< 2 ms`）已上线；
  - 已预留兼容 OpenAI Chat Completions 协议的环境变量挂载入口（`CABIN_LLM_API_KEY`、`CABIN_LLM_BASE_URL`、`CABIN_LLM_MODEL`）。
- **本板块负责同学需要做什么**：
  1. **大模型接口接入与严格证据约束 Prompt 设计**：在 `engine/llm_copilot.py` 中完善云端或本地多模态/大语言模型调用逻辑与系统提示词，强制输出标准结构化 JSON（风险等级、简短态势摘要、自然语音播报话术），确保话术 100% 忠实于输入遥测字段，严禁编造底层未检测到的险情。
  2. **分人群差异化主动关怀与节流冷却策略**：结合乘员属性（儿童/青少年/成人、主驾/副驾、违规持续时长）设计分层劝导语气，并优化平稳态静默与同类告警冷却机制，避免频繁重复打扰驾驶员。
  3. **大模型介入专项指标实测**：基于基准与边界场景，统计「遥测证据一致性（%）」、「越界幻觉率（%）」、「平稳态静默不打扰率（%）」以及云端首字响应耗时与断网自动退回本地兜底的切换耗时（`ms`）。
- **本地自测与验证方式**：
  ```bash
  # 配置大模型密钥（未配置时自动验证本地规则兜底）
  # PowerShell 示例：$env:CABIN_LLM_API_KEY="sk-..."; $env:CABIN_LLM_BASE_URL="https://..."; $env:CABIN_LLM_MODEL="..."
  python server.py --host 127.0.0.1 --port 18768 --local-open
  # 打开演示台点击底部「刷新当前帧研判」或切换告警片段即可观察返回话术与耗时
  ```

---

<a id="module-04"></a>
### 04 · 前端视觉与交互

- **专属修改文件**：[`web/index.html`](./web/index.html)、[`web/js/app.js`](./web/js/app.js)、[`web/js/stage.js`](./web/js/stage.js)、[`web/js/twin.js`](./web/js/twin.js)、[`web/styles/cockpit.css`](./web/styles/cockpit.css)（新建分支建议：`feat/ui-cockpit-xxx`）
- **目前已实现基线**：
  - 「座舱感知演示台」与「研发协作与评测台」一级分屏已上线；
  - 左视口纯净光学原片 + 右视口 `60Hz` 前排双席数字孪生姿态舱（生物力学防抖骨骼、三态发光安全带、脊柱倾角、告警热力时间轴）已完成；
  - 树莓派 `1280×800` 车载触控大屏纯净终端模式（`--car-screen` / `/?mode=car`）一屏零裁切适配与硬件遥测条已上线。
- **本板块负责同学需要做什么**：
  1. **主动安全关怀语音合成播报联动**：基于浏览器 `Web Speech API`（`window.speechSynthesis`）将底部「座舱态势关怀」话术转化为真人语音播报，提供自动播报/静音切换开关及高危告警提示音，并做好同文防重复朗读节流。
  2. **答辩演示可解释性交互增强**：新增「防抖滤波前原始关键点 vs 滤波后平滑骨骼」一键对比开关等可视化辅助功能，细化主驾持续离盘与安全带异常时的座舱视觉呼吸反馈。
  3. **多终端响应式与车载触控体验打磨**：保障桌面宽屏、笔记本窄屏及树莓派 `1280×800` 物理屏下的按钮触控热区、对比度与流畅度；修改前端静态文件后同步递增 `web/index.html` 中的 `?v=` 版本号并通过回归脚本。
- **本地自测与验证方式**：
  ```bash
  # 启动本地服务并校验 JS 语法
  node --check web/js/app.js
  python server.py --host 127.0.0.1 --port 18768 --local-open
  # 桌面全功能视图：http://127.0.0.1:18768/
  # 预览 1280×800 车载大屏布局：http://127.0.0.1:18768/?mode=car
  ```

---

## 三、完整评价指标定义与 PR 协同规范

完整的六大维度 16 项评价指标计算公式、内置基准集基线表与 GitHub Pull Request 协同规范请查阅：[研发协作分工与六维评价指标方案.md](./研发协作分工与六维评价指标方案.md)。
