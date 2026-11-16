# 本批任务：无硬件开发与协作规范

- 基线：`main@3b29c86`；工作分支：`feat/local-mock-collaboration`。
- 已有改动：README、C++ 最新帧入口、摄像头网页/服务/worker、启动脚本及摄像头验证记录，均属于本次明确要求同步的范围。
- 交付：同步既有改动；同一网页支持 Python 标准库模拟服务；固定目录、契约、检查入口与分支协作流程。
- 排除：云端网站/账号/上传/云端存储迁入、模型训练、真实文件删除、整库结构迁移、树莓派正式服务替换。
- 调用链：网页 → `serve.py` HTTP → `session.py` 会话状态 → `backends.py` 真实进程或模拟帧 → 同一快照 → 网页。
- 文件理由：网页 assets 拆出样式/显示/交互以减少多人冲突；session 集中状态与代次；backends 隔离硬件依赖；fixtures 为可复用合成样例；tests 用实际 HTTP 和假时钟验证行为；docs 为唯一约定入口。
- 契约：保留 `/api/live` 和 `/api/control`；新增 `api_version`、`mode`、`generation`、`capabilities`、`occupied`、`has_result`；仅模拟服务提供 `/api/mock` 和当前模拟结果删除。
- 验收：正常开始/暂停/继续/停止/完成；占用冲突；错误及恢复；活动任务禁止删除；跨代次旧帧丢弃；真实模式拒绝模拟控制；不暴露源码/日志；Windows 本机及 Linux 检查。
- 授权：本地修改、验证、提交、推送功能分支并建立 PR。未要求部署树莓派正式服务；本批不自动合并主分支。
- 验证证据：见 `docs/validation/local-development.md`，区分自动测试、硬件检查和未测事项。
