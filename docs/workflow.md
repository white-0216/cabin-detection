# 小组开发、合并和发布

## 没有树莓派：先跑模拟网页

安装 Python 3.10 或更新版本即可；无需 pip 安装、Node、CMake、OpenCV、模型运行库。首次拉取私有仓库仍需 GitHub 访问权限。

```sh
git clone https://github.com/white-0216/cabin-detection.git
cd cabin-detection
python live-web/serve.py --mode mock
```

Windows 若没有 python 命令可用 `py -3 live-web/serve.py --mode mock`；Linux/macOS 使用 `python3`。浏览器打开 `http://127.0.0.1:8766`，必须看到“模拟开发模式 · 非真实 AI 检测”。端口冲突时加 `--port 8770`，访问对应端口。

启动前先确认功能已合并到 main；尚在本次 PR 时先执行 `git fetch origin`、`git switch --track origin/feat/local-mock-collaboration`。不从过期的 main 开新功能，以免漏掉模拟开发支持。

页面操作：

1. 点击“开始模拟检测”：加载 → 推理 → 约 9 秒后完成；支持暂停、继续、停止。
2. 用“测试场景”选择空闲、持续推理中、其他组员占用、检测完成或异常，点击“切换场景”。固定推理中场景不会自动结束。
3. 占用时不能开始；切回空闲释放。异常可直接重新开始，也可切空闲清掉故障。
4. 完成/停止/异常后有帧时可以“删除模拟结果”；确认后清空本机服务内存，刷新不复现旧结果。

所有数字、画面和占用姓名都是合成演示；结果不落盘。多个浏览器窗口共享这一个本机服务。每位队友在自己电脑启动一份即可独立开发；这不是联网多人协作服务器。退出终端 Ctrl+C 清空模拟状态。

## 开发时怎么改

网页不需要打包：修改 HTML/CSS/JS 后刷新浏览器即可。修改 Python 或 fixtures 后重启本地服务。不要直接用 file:// 打开 HTML，它需要同源 HTTP 接口。

具体文件归属见 [development.md](development.md)，公共字段见 [api.md](api.md)。建议先让 AI 读 AGENTS.md，再限定负责路径和验收场景。即使只改颜色，也用模拟完成/异常和窄屏核对文本可读性。

## 统一检查

```sh
python scripts/check.py
```

检查源码语法、已有 28 项资产哈希、配置引用、夹具、会话/HTTP/子进程行为。若装有 Node.js，还检查 JS 语法；没有 Node 会明确输出 SKIP，不冒充完整前端验收。

界面改动需要浏览器验收。人工按上面四步走完并记录浏览器/结果，或安装可选工具：

```sh
npm install --no-save --package-lock=false playwright@1.62.1
npx playwright install chromium
node tests/browser-smoke.cjs
```

测试自动启动独立端口的模拟服务，完成后关闭。已有 Edge 可用 `BROWSER_CHANNEL=msedge`（PowerShell：`$env:BROWSER_CHANNEL='msedge'`）；python 命令不同可设置 `PYTHON=python3`。这些工具只用于浏览器测试，不是运行网页的依赖。

CI 配置在 `.github/workflows/check.yml`，对 Windows/Linux 运行同一个 check.py；不在 CI 中用模拟测试宣称真实模型已通过。浏览器自动检查为单独本机验收，不包含在当前 CI。

## 分支、提交与合并

```sh
git switch main
git pull --ff-only
git switch -c feat/你的任务名
# 修改和验收
python scripts/check.py
git diff --check
git add 具体修改的文件
git diff --cached
git commit -m "说明具体行为变化"
git push -u origin feat/你的任务名
```

在 GitHub 开 PR 到 main，填写问题/改后行为、验证证据、未测项与部署影响。由队友审阅、检查 CI，确认后通过 GitHub 合并；不要直接推 main 或 force push。AI 仅在本次明确授权范围内合并/部署。五人职责建议见 development.md；共享字段改动让接口和算法负责人一起看。

有冲突时先理解对方修改再解决，不能用“全部接受我的版本”覆盖。浏览器界面发布与真实推理验证分开；更改 main 不会自动改树莓派或另一个云端网站。

## 在树莓派上验证与发布

真实依赖安装和编译命令以根 README 为准；先确认无人推理、摄像头未被其他服务占用。用新的发布目录克隆/检出明确提交，执行：

```sh
sh build.sh
python3 prepare-input.py
python3 scripts/check.py
python3 scripts/check-pi.py --source video
# 需要摄像头现场验证时再运行：
python3 scripts/check-pi.py --source camera
```

check-pi 会在独立回环端口启动真实网页服务，验证首帧、暂停、继续、停止与模型进程退出；不修改正式服务、不写系统配置。需要模型、编译结果和相应输入，不能在无硬件电脑上拿它代替 mock。

确认后手动启动 `DMS_WEB_HOST=<树莓派实际IP> sh start-web.sh`。默认端口 8766；新版本改了 Python 模块和 assets，**不要只复制 index.html**，应部署同一提交的完整 live-web/、live-worker.py、config/ 及匹配的 C++ 构建。

发布前记录旧代码提交、启动方式、环境变量以及必要配置备份；新目录验收后再停止旧服务、启动新目录。失败则停止新服务、按旧目录和原启动方式恢复。旧版 C++ 二进制只在配置和协议兼容时复用；改变源码则重编译。此本地服务无数据库迁移，真实 results/ 不属于代码回退范围；模拟内存状态无需备份。

正式验收需现场人物、安全带、机位与标定数据；默认带旧框的样本只能验证程序流程。记录真机版本、来源、帧数、耗时和未测项到 docs/validation/，不要上传个人录像与密钥。
