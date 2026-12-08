# 本批任务：演示界面第一阶段

- 问题：检测结果不直观；前端忽略 `observations/events`；未知、无目标和未启用表达不清；状态变化、定格结果和断线状态不突出；次要属性重复。
- 基线：`main@53534c0`；工作分支：`feature/demo-ui`；开工时工作区无未提交改动。
- 已有改动：无。当前本地 8766 端口运行 mock 服务，仅用于界面预览。
- 目标：不改公共 API，消费每帧已有的 `observations/events`；突出座位摘要、异常和页面收到的状态变化；明确暂停/停止/完成后的定格结果与断线状态；减少重复属性和中英文混杂。
- 负责路径：`live-web/index.html`、`live-web/assets/dashboard.css`、`live-web/assets/display.js`、`live-web/assets/controller.js`；浏览器验收更新 `tests/browser-smoke.cjs`。浏览器发现并修复 mock 遮挡读数仍继承旧值、固定场景首帧被重复发布并覆盖事件的问题，补充 `live-web/observations.py`、`live-web/backends.py`、`tests/test_observations.py`，不改变接口结构或真实推理行为。
- 兼容：保留 `/api/live`、`/api/control`、`/api/mock` 及全部现有字段；旧服务缺少读数对象时按原字段回退；不另造任务状态机或第二套 HTTP 服务。
- 排除：逐目标 `detections[]`、检测框覆盖层、模型/C++ 改动、真实推理性能变化、数据库与完整历史事件服务、提交/推送/合并/部署。
- 验收：统一检查通过；开始/暂停/继续/停止/完成/删除；多人、无目标、遮挡、危险姿态、占用、异常与恢复；pose/full；断线和定格标识；390px 窄屏无横向溢出；无浏览器脚本错误。
- 授权：本地修改和自动/人工浏览器验证；不提交、不推送、不部署树莓派。
- 修改前检查：`python scripts/check.py` 通过，16 项测试中 1 项因 Windows 不支持 Linux abstract Unix socket 跳过。
- 最终验证：统一检查通过（16 项通过、1 项平台跳过）；JS 语法与 `git diff --check` 通过；Playwright 1.62.1 + Edge 完成开始/暂停/继续/停止、无新帧外部暂停恢复、pose/full、多人/空/遮挡/危险、占用/异常/完成/删除/重载、断线和 390px 窄屏验收，无页面脚本错误。
- 截图：`outputs/demo-ui-phase1/`，包含完整运行、暂停、停止、四种检测场景、断线和手机端；已人工查看桌面、遮挡、危险姿态与手机截图，未见重叠或横向溢出。
- 未测：树莓派真实模型、摄像头、真实性能和实际识别准确率；本批 mock 结果不构成真实效果证据。
