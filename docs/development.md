# 开发规则与路径归属

本约定依据用户提供的《通用开发规范与 AI 协作指南》（2026-10-15）前九章适配。原文的 AI-homework 专用目录、Python 版本和业务协议不适用于本项目，不照搬。此文件是工程约定的唯一维护位置，AGENTS.md 只保留入口和硬约束。

## 当前架构

```text
live-web/index.html + assets/   网页布局、显示和交互
        ↓ GET /api/live、POST /api/control
live-web/serve.py               HTTP 校验、静态白名单
        ↓
live-web/session.py             会话状态、占用、代次与模拟结果删除
        ↓
live-web/backends.py
  ProcessBackend → live-worker.py → C++ person_pipeline_app → JPEG + ui_state
  MockBackend    → fixtures/ → 合成帧（不执行模型）
```

两种模式的字段语义相同；真实模式不会提供模拟控制。云端网站、云端身份与存储不在本仓库，本地服务没有账号系统。CLI `run-pi.py` 是离线实验入口，不参与网页会话管理；不要同时让 CLI、局域网页或另一个外部服务占用同一摄像头进行推理。

## 改什么，去哪里

| 工作 | 唯一负责路径 | 约束 |
|---|---|---|
| 页面结构、文案、无障碍 | `live-web/index.html` | 不塞模型/设备判断 |
| 颜色、布局、窄屏适配 | `live-web/assets/dashboard.css` | 沿用现有主题 |
| 检测字段显示、状态卡片 | `live-web/assets/display.js` | 显示格式化，不新增检测算法 |
| 按钮、HTTP、轮询、旧响应保护 | `live-web/assets/controller.js` | 服务端快照为任务状态权威 |
| HTTP 路由、参数/来源校验 | `live-web/serve.py` | 仅入口适配，不复制生命周期规则 |
| 状态、占用、代次、删除权限 | `live-web/session.py` | 公共规则集中，跨入口复用 |
| 进程管理和模拟数据发生器 | `live-web/backends.py` | 只有真实适配器可启动 worker |
| 可人工编辑的小型模拟帧 | `live-web/fixtures/frame.json`、`cabin.svg` | 必须标注 synthetic，沿用真实字段含义 |
| 模型进程参数和帧传输 | `live-worker.py` | 不与浏览器混杂；配置复用 `config/` |
| C++ 检测流程、行为规则、画框 | `greey0417/pipeline/src/`、`include/` | 只改目标模块；不要复制第二套 main |
| 各模型推理适配 | `greey0417/modules/<模型>/` | 先明确输入张量、输出含义和平台 |
| 现有模型和 ARM64 运行库 | `greey0417/models/`、`third_party/` | 更新来源、大小、SHA-256 到 `assets-manifest.json` |
| 两种推理配置 | `config/pose.json`、`config/full.json` | 使用 `{ROOT}`，不写个人绝对路径 |
| 编译及离线实验入口 | 根目录已有 `build.sh`、`prepare-input.py`、`run-pi.py` 等 | 稳定入口不迁移；新增检查脚本放 scripts |
| 正式自动检查入口 | `scripts/check.py` | CI 调用同一个入口，不另建一套校验 |
| Python 行为回归、浏览器验收 | `tests/test_*.py`、`tests/browser-smoke.cjs` | 测试与运行代码分开 |
| 任务卡、验证证据 | `docs/tasks/`、`docs/validation/` | 记录版本、命令、结论和未测项 |
| 本机实际视频、标注等 | `data/local/`（按需创建，Git 忽略） | 默认不提交组员个人录像 |
| 推理结果、运行日志 | `results/`，网页 worker 日志为 `results/live-web/worker.log` | 不放 live-web 静态资源目录 |
| 截图、临时导出、发布包 | `outputs/`、`artifacts/`（忽略） | 不提交二进制构建产物 |
| 已有实验输入 | `samples/`、自动生成的 `validation-inputs/` | 样本自带旧框，不能证明准确率 |

不预先创建无实现的雷达、训练、云端、算法插件等空壳目录。确定任务后再分配路径。既有模型/示例视频已入库，是当前资产约定；不是要求以后把全部训练数据和新权重都直接加入 Git。

## 五人协作建议

| 人员角色（由小组自行认领） | 主责 | 交接证据 |
|---|---|---|
| A 界面与体验 | HTML/CSS | 桌面/手机截图、清晰操作流程 |
| B 交互与接口联调 | controller.js、display.js | 五种模拟场景、异常恢复、字段对照 |
| C 推理与性能 | C++、modules、模型配置 | 同一输入/环境的耗时、帧数和质量记录 |
| D 设备与服务 | worker、backends、serve、session | 摄像头、进程退出、冲突与恢复验证 |
| E 测试与集成 | tests、scripts、文档、演示素材 | 验收清单、测试记录、PR 与发布版本 |

这不是权限限制。共享字段由 B/D 共同核对，模型含义由 C 确认，E 维护统一检查入口；改他人负责路径前在任务卡说明，不擅自改接口后让队友猜。

## 每次开发的工程要求

- 开工先检查 `git status`、当前分支和基线；任务卡说明输入、输出、排除项、受影响文件及验收。
- 复用已有入口。按变化原因拆文件，不以“一按钮一文件”或任意行数强制拆分。
- 异步结果绑定 generation；切换、删除、重新开始时递增。旧 HTTP 响应及旧进程事件不能覆盖新会话。
- 成功含必要收尾：真实进程退出并回收后才发最终状态；模拟完成代表最后一帧已在内存中可读，不能声称生成了真实视频。
- 不自动重复可能已执行的控制请求。超时先查询 `/api/live`；重连不重新启动任务。
- 使用现有配置权威：服务 CLI 参数优先于对应环境变量，再采用默认值；模型配置路径由 worker 按 `config/` 读取并替换 `{ROOT}`。旧部署无 config 时的 command.json 回退只作兼容，不作为新增配置入口。
- 模拟运行仅需 Python 3.10+ 标准库；树莓派基线为 Debian 12/Python 3.11/ARM64，C++17、OpenCV 4.6、ONNX Runtime 1.18.1。不要套用原指南其他项目的 Python 3.14 要求。
- JS 语法检查用 Node.js 22+；浏览器自动检查可选使用 Playwright 1.62.1。均非模拟服务运行依赖。
- 核心行为测试覆盖失败、等待、恢复、并发及旧结果。假时钟控制模拟进度；进程测试保留真实子进程/管道，只替换模型生产者。
- 规则落入实际检查才算门禁。当前 CI 是运行检查，不代表 GitHub 已配置必须通过的分支保护；不要把文档写成权限保证。
- 供应商运行库发行目录参与字节哈希，由 `.gitattributes` 的 `-text` 保真。不要为了源码换行规范覆盖这条规则，也不要改清单去适应被换行转换破坏的资产。
- 用户交付说明、版本记录与开发规则各司其职。公共字段只维护 `docs/api.md`，不在其他文档复制完整字段表。

## 给 AI 的任务模板

```text
先读 AGENTS.md 和对应开发文档。
本次目标/用户操作：
工作分支与基线：
已有未提交改动：
允许改的路径：
输入、输出和兼容要求：
正常/失败/恢复的验收：
不做的内容：
授权范围（本地、测试、推送、合并、部署）：
完成后报告实际测试结果、改动与未测项，不用模拟结果证明真实效果。
```
