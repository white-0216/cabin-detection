# 本地模拟开发验收记录

验收日期：2026-11-16（以 Windows 主机日期为准）。基线 `3b29c86`；已有摄像头/实时输入同步提交 `7ac4b37`；模拟与共享会话实现提交 `251b1f5`。后续文档/CI 提交不改变该运行实现。

## 本机静态与离线检查

- Windows：`python scripts/check.py` 通过，12 项会话、HTTP 和真实子进程管道测试通过。
- 检查已有 28 项模型/运行库/样例资产的大小与 SHA-256，全部匹配；两种配置引用文件齐全。
- Python/JavaScript 语法、JSON 夹具、SVG、HTML ID 与静态资源引用检查通过。
- 行为覆盖：初始化/出帧/暂停/恢复/完成、五种场景、活动任务禁止删除、重复删除、两次并发开始只有一次成功、异常保留和恢复、旧生产者事件丢弃、服务重启换 session_id、真实模式拒绝模拟入口。
- HTTP 覆盖实际服务：接口返回、状态冲突、非法 JSON 形状、跨站请求/Host 拒绝、源码/日志/目录不作为静态文件暴露。
- 子进程测试保留真实进程与 stdin/stdout 管道，仅用小程序替换模型生产者；验证暂停/继续/退出回收、错误原因保留、损坏输出终止。

## 浏览器

Windows Edge 无头模式，Playwright 1.62.1，运行 `node tests/browser-smoke.cjs` 通过。

验证同一网页的模拟标识、开始/暂停/继续/停止、占用与按钮禁用、异常恢复、完成、删除后刷新不显示旧结果，以及 390 px 宽度不横向溢出；无 JavaScript 页面异常。模拟危险姿态使用真实字段枚举，修复了显示函数提前替换下划线导致中文提示未映射的问题。

未验证 Safari/Firefox；浏览器测试中的画面和数值为合成数据，不用于模型性能或准确率结论。

## 树莓派真实依赖检查

设备：Raspberry Pi，Debian 12 ARM64、Python 3.11.2、CMake 3.25.1；使用现有 OpenCV/FFmpeg 和仓库附带 ONNX Runtime。

在独立目录 `/tmp/cabin-repo-verify-20261116` 展开本批源码，未替换正式项目目录或停止云端代理服务。执行：

```sh
python3 scripts/check.py
sh build.sh
python3 prepare-input.py
python3 scripts/check-pi.py --source video
python3 scripts/check-pi.py --source camera
```

- Linux 上离线检查同样通过 12 项测试。
- `person_pipeline_app` 从本批源码编译完成，退出码 0。
- 真实样例视频：首帧 0、恢复后帧 1；JPEG 与 ui_state 帧号一致，暂停/恢复/停止通过，worker 已回收。
- 真实 USB 摄像头：首帧 0、恢复后帧 1；相同生命周期检查通过，worker 已回收。
- 检查中最后一帧 processing_ms 分别约 86.74 ms（视频）、26.12 ms（摄像头）。仅是两帧短流程检查，**不是新的平均性能数据或有人场景速度结论**。
- 树莓派系统日期停在 2026 年 7 月，打包展开和 make 提示文件时间在未来/clock skew；仍完成编译和真实运行。未改系统时钟，后续正式基准应先校准时间。本地服务间隔/超时使用单调时钟。

本批未重新验证完整模式、人群/儿童座椅/危险姿态准确率、车内标定、LCD、长时稳定性，也未发布新正式树莓派服务。此前摄像头数据见 `docs/usb-camera-20261113.md`，不得混作本批完整验收。

## CI 与交付

配置 Windows/Linux × Python 3.10/3.11 的 GitHub Actions，调用统一检查入口并安装 Node 22 作 JS 语法检查。远端执行状态以 PR 的实际 Actions 结果为准；本文件不把“已配置”写成“已通过”。

首次远端 Windows CI 在 ONNX Runtime 的 GIT_COMMIT_ID 字节哈希处失败：干净检出时 Git 的 CRLF 转换改变了供应商文件。本机原工作目录保留了原始字节，因此先前本机检查没有触发。修复为在 `.gitattributes` 对已纳入清单的 vendor 发行目录设置 `-text`，保留原始字节，不修改清单哈希、不跳过校验；再以 `core.autocrlf=true` 导出全新 Windows 检出进行回归。Linux 首轮已通过，修复后重新检查远端矩阵。

功能分支按三部分提交：已有能力同步、模拟模式与测试、协作文档及 CI。云端网站未纳入；真实模型文件未修改。分支完成后推送并建立 PR，不自动合并或部署正式服务。
