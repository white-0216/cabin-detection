# 开发规范、路径归属与测试防冗余约定

本规范结合《人工智能系统实训》智能座舱项目的实际架构（边缘树莓派 5 车载屏 + 免硬件在线双席孪生与四板块评测平台），对通用开发规范做了**轻量化裁剪**。本文件是仓库工程约定的唯一维护位置，`AGENTS.md` 仅保留硬约束速查入口。

---

## 一、两层系统定位（主次清晰，互不干扰）

1. **主力演示、车载屏与四板块协作平台：`cabin-platform/`（默认端口 `18768`）**
   - 直接复用仓库内 `greey0417/models/` 六模型 ONNX 权重，零第三方 Web 框架依赖；
   - 同时支持三种运行形态：
     - **本地免硬件开发**：`python server.py --host 127.0.0.1 --port 18768 --local-open`
     - **树莓派 `1280×800` 纯净车载屏终端**：`python server.py --host 127.0.0.1 --port 18768 --car-screen`（开放 `/dev/video0` 实时抓拍与硬件遥测，隐藏「开发与评测」入口）
     - **公网团队协作与免硬件评测站**：绑定 `--allowed-host` 与九宫格滑块双步防扫门禁（开放录像回放、MP4 上传六模型推理、真值打标导出 CSV 与协作看板，强制禁用主动摄像头抓拍）。
2. **底层 C++ 推理流水线与早期本地原型：`greey0417/` + `live-web/`（默认端口 `8766`）**
   - 承载早期 C++17 / OpenCV 流水线源码、模型资产清单以及无三方包模拟会话原型；
   - 保持向后兼容与 `scripts/check.py` 回归保护；除非专项研究底层 C++ 算子编译，四个协作板块日常迭代均在 `cabin-platform/` 内完成。

---

## 二、代码归属与跨板块接口

### 1. 主平台 `cabin-platform/` 职责领地

| 角色 / 模块 | 唯一负责路径 | 边界与约束 |
| :--- | :--- | :--- |
| **公共宿主与门禁底座** | `cabin-platform/server.py`、`cabin-platform/engine/contract.py` | 路由、九宫格滑块门禁、相机 10s 租约仲裁、标准帧契约；四板块日常无需改动 |
| **01 · 树莓派帧率与功耗** | `cabin-platform/engine/local_infer.py`、`engine/pi_bridge.py`、`engine/accel_backends.py`、`deploy/` | 六模型推理提速、V4L2 采集、SSH 严格主机指纹直连与片上温升/内存遥测 |
| **02 · 测试与评价指标** | `cabin-platform/engine/metrics_eval.py`、`data/eval/*_gt.json` | 指标核算脚本扩展、区间真值与 CSV 导出；不硬编码个人绝对路径 |
| **03 · 大模型问答与复核** | `cabin-platform/engine/llm_copilot.py`、`engine/driver_vision.py` | 本地规则、问答、授权双帧视觉复核。文字可切换 CPA，图像仅发千问，分开记录耗时与采用来源 |
| **04 · 前端视觉与交互** | `cabin-platform/web/index.html`、`web/js/*.js`、`web/styles/cockpit.css`、`web/access.html` | 双空间界面、60Hz 双席数字孪生与 `1280×800` 车载屏适配；改静态脚本同步更新 `?v=` 版本号 |
| **协作看板持久化** | `cabin-platform/engine/team_hub.py` | 运行态生成的 `data/team_progress.json` 与 `data/uploads/*` 已由 Git 忽略，不提交入库 |
| **四板块交付指南与验收口径** | `cabin-platform/README.md`（含 `#module-01` ~ `#module-04` 锚点） | 与网页「开发协同指南」的 `README ↗` 跳转一一对应，不在其他文档重复维护第二份分工表 |

### 2. 底层 C++ 与保留原型路径

| 内容 | 路径 | 约束 |
| :--- | :--- | :--- |
| 模型权重与 ARM64 运行库 | `greey0417/models/`、`greey0417/third_party/` | 参与 `assets-manifest.json` 28 项 SHA-256 校验，受 `.gitattributes` `-text` 保真保护 |
| C++ 推理源码与配置 | `greey0417/pipeline/`、`greey0417/modules/`、`config/{pose,full}.json` | 配置统一使用 `{ROOT}` 占位符，更新字段参考 `docs/api.md` |
| 早期本地模拟网页原型 | `live-web/`、`live-worker.py` | `session.py` 与 `backends.py` 既有行为受根 `tests/` 保护，不随意搬迁删除 |
| 历史过程归档 | `docs/tasks/`、`docs/validation/` | 早期固件式批次留档（只读归档）；**新迭代直接在 PR 描述与平台看板记录，不再新建过程任务卡文件** |

---

## 三、测试体系与防冗余规范（核心门禁）

为防止多轮迭代或 AI 辅助开发产生大量一次性冗余测试脚本，全仓测试严格收口如下：

| 层级 | 固定文件位置 | 触发入口与职责 |
| :--- | :--- | :--- |
| **统一自动门禁（必跑）** | `scripts/check.py`（CI 同入口：`.github/workflows/check.yml`） | 一键检查全库 Python AST、HTML 唯一 ID 与静态引用、Node JS 语法、28 项资产哈希、根 `tests/` 及 `cabin-platform/tests/` 单测 |
| **主平台 Python 单测** | `cabin-platform/tests/test_cabin_platform.py` | 按职责内分 `DeviceIdentityAndLeaseTests`、`AccessGateAndUploadTests`、`MetricsAndCopilotContractTests` 三个测试类 |
| **主平台浏览器回归** | `cabin-platform/tests/browser_capture_regression.cjs` | 修改抓拍状态机、车载模式或核心前端交互时使用无头 Edge/Chromium 执行 |
| **保留原型单测与冒烟** | `tests/test_*.py`、`tests/browser-smoke.cjs` | 守护 `live-web` 会话状态机与子进程管道兼容性 |

**四条防冗余硬规则**：
1. **先并入、不堆文件**：主平台新增 Python 回归统一并入 `cabin-platform/tests/test_cabin_platform.py` 对应测试类；新增浏览器断言并入 `browser_capture_regression.cjs`。**严禁**按 PR 编号、日期、轮次或组员名新建 `test_pr6.py`、`test_fix2.py`、`verify_ui.cjs` 等零散文件。
2. **业务语义命名**：测试方法命名描述长期成立的业务约束（如 `test_aborted_video_upload_cleans_partial_file_and_skips_queue`），不得出现 `test_p2_...`、`test_bugfix_...`、`test_new_...` 等临时标签。
3. **临时目录隔离、零落盘污染**：平台单测统一继承 `CabinHttpTestBase`（通过 `AppContext(..., data_dir=TemporaryDirectory)` 隔离运行目录），禁止向仓库真实 `cabin-platform/data/` 写入测试产物；跑完测试后 `git status` 必须完全干净。
4. **一次性脚本不入库**：排障用的临时复现、页面截图比对、SSH 批量部署脚本一律放在仓外临时目录或被 `.gitignore` 忽略的 `outputs/` 目录，验证完毕提取核心断言入正式单测后即可清理。

---

## 四、交付复核与维护

主平台已进入演示验收阶段。网页「开发与评测 → 开发协同指南」展示各板块成果和现场复核步骤。[平台指南](../cabin-platform/README.md)维护操作步骤，[基准附录](../cabin-platform/研发协作分工与六维评价指标方案.md)记录样本与计算结果。

1. **复现环境**　记录提交号、运行端、输入片段或摄像头节点、推理档位。明确使用内置回放、上传推理、模拟响应还是真机采集。
2. **核对证据**　检查席位和帧号。模型演示记录采用来源、请求耗时、是否复用或回退。跳转候选点不应上传图片。
3. **登记结果**　在相应板块添加验收项，复查后勾选并记录结果。看板数据保存在各自部署，GitHub 讨论与本地看板独立。只提交脱敏结论，组内四段素材、个人配置及运行数据留在部署环境。
4. **维护入口**　变更板块说明时同步检查 `engine/team_hub.py`、网页指南与文档锚点。升级看板时验证原有计划、负责人、手动指标和更新记录仍可读。

### 修改代码后的验证

```bash
# 1. 拉取最新主分支并切出板块特性分支
git switch main && git pull --ff-only
git switch -c feat/eval-metrics-f1   # 示例：pi-fps / eval-metrics / llm-copilot / ui-cockpit

# 2. 本地免树莓派启动主平台联调
cd cabin-platform
python server.py --host 127.0.0.1 --port 18768 --local-open

# 3. 提交前在仓库根目录跑统一门禁（与 GitHub Actions CI 完全一致）
cd ..
python scripts/check.py

# 4. 界面或交互变更另跑浏览器回归，需本机已安装 Playwright 与 Edge
node cabin-platform/tests/browser_capture_regression.cjs
```

- **契约与状态纪律**：异步抓拍、定时轮询和图像解码必须校验运行代次或上下文，防止迟到旧响应覆盖新状态；公共 JSON 新增字段提供安全默认值。
- **诚实报告验证范围**：区分“离线单测 / 免硬件上传评测通过”与“树莓派 5 `/dev/video0` + `1280×800` 物理屏实测通过”，未连接树莓派硬件验证的部分在 PR 中如实注明即可。
