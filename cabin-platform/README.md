# 智能座舱交互监测平台（`cabin-platform`）

面向《人工智能系统实训》构建的前排双席多模型协同座舱感知演示、车载触控屏直显与四板块并行研发评测平台。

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

## 二、四大板块专属代码领地（零合并冲突架构）

`server.py` 与 `engine/contract.py` 已解耦为只读公共宿主底座，四个协作板块日常仅需修改各自领地文件：

| 协作板块 | 专属负责目录与文件 | 说明 |
| :--- | :--- | :--- |
| **01 · 树莓派实时帧率与功耗优化** | `engine/local_infer.py`、`engine/pi_bridge.py`、`deploy/` | 六模型 ONNX 推理加速、`/dev/video0` 本机直采、功耗与温升脚本 |
| **02 · 测试验证与评价指标体系** | `engine/metrics_eval.py`、`data/eval/*_gt.json` | 边界测试集打标、十项自动核算指标扩展、答辩汇总 CSV 导出 |
| **03 · 多模态大模型态势介入** | `engine/llm_copilot.py` | 主动安全关怀提示词、状态跃迁节流触发策略、云端/本地双模兜底 |
| **04 · 前端视觉与演示交互优化** | `web/index.html`、`web/js/*.js`、`web/styles/cockpit.css` | 双席数字孪生座舱渲染、`1280×800` 车载屏交互、语音合成播报联动 |

完整的团队分工边界、GitHub PR 协同流程与六维 16 项评价指标定义请查阅：[研发协作分工与六维评价指标方案.md](./研发协作分工与六维评价指标方案.md)。
