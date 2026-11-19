# 小组联调入口

本分支为 `feat/team-inference-tools`。在干净的仓库副本执行下面两条命令，然后按自己的任务选择入口。

```sh
git fetch origin --tags
git switch feat/team-inference-tools
```

| 使用者 | 从哪里开始 | 能看到什么 |
|---|---|---|
| 前端同学 | `python live-web/serve.py --mode mock`，浏览器打开 http://127.0.0.1:8766 | 在“测试场景”切换多人、无目标、遮挡、危险提示；接口和画面同步更新 |
| 整理测试视频的同学 | 先给视频记录场景和预期出现异常的时间段，在约好的树莓派时段运行下方命令 | 每段视频的结果、时间、失败原因与回看文件 |
| 探索外部大模型的同学 | 直接读取 [真实事件样例](../examples/detection/events.jsonl)，每行一个 JSON 对象 | 哪一帧、哪个分区、哪个字段发生了什么变化。可在自己电脑生成解说和报告 |
| 对接后端的同学 | [真实 HTTP 快照节选](../examples/detection/live-snapshot.json)、[连续三帧](../examples/detection/frames.json)、[接口契约](api.md#检测读数和事件-v1) | 可核对原生字段、标准状态和时间单位 |

样例来自树莓派对仓库车内示例视频的真实推理，只保留检测数据。HTTP 节选省去图像、会话标识与占用对象。逐帧样例和事件覆盖同一段视频的第 0～2 帧。第 0 帧目标数为 5，第 1 帧为 2；讲解应写“检测目标数变化”，素材没有逐帧人数真值。四种开发场景则带有明确的模拟标记。

## 在树莓派批量测试一组视频

在单独的检出目录选择要测的提交，运行 `sh build.sh`。需要项目原有的 OpenCV、模型库和 FFmpeg（含 ffprobe）。`prepare-input.py` 仅在需要仓库示例时运行，自带视频可直接作为输入。

先查看已有服务并与使用者确认测试时段。把当前启用的服务名称记下来，在网页点停止推理，再停止对应服务。旧版服务随时可能收到新的任务，批量入口在它们运行时会提示占用。

```sh
systemctl --user is-active cabin-display.service cabin-cloud-agent.service
# 仅停止当前启用且约好暂停的服务，例如
systemctl --user stop cabin-display.service
python3 scripts/batch-videos.py data/local/team-videos --profile pose --save-video
```

可传多个文件或目录。目录只扫描第一层的常见视频格式，按文件名顺序逐个运行。默认使用未标定区域。仅当机位与仓库车内样本一致时加 `--sample-calibration`。用 `--profile full` 测完整模式，默认每个模型进程限时 3600 秒，可用 `--timeout` 调整。设备占用时先协调，脚本不会停止其他任务。

入口打印本次结果目录。每次默认生成新的 `results/batch/<运行编号>/`，也可用 `--output` 指定尚未存在的目录。结束后按原先记录恢复服务；若原本在演示，同时恢复原输入与推理模式。

| 文件 | 怎么用 |
|---|---|
| `summary.json` | 查看每段输入的文件名、SHA-256、结果目录、状态、总耗时和错误。记录配置、可执行文件哈希及可用的 Git 提交。遇到坏文件继续下一段，整批只要有失败便返回非零 |
| `001/frames.jsonl` | 每行是一帧的原始 UI 状态与处理毫秒数。只有校验帧数和帧序通过才标记完成 |
| `001/frame-times.json` | 按从零开始的帧编号索引视频时间（秒）。从第一帧时间戳起算；缺失时保留 null |
| `001/events.jsonl` | 首帧各字段的初始值，随后只记录发生变化的功能字段。联合运行编号、结果目录、帧号和字段可定位记录 |
| `001/inference.log`、`ui_state.json` | 复查模型日志和最后一次输出；预检阶段失败时原因直接保存在 summary |
| `001/annotated.mp4` | 指定 `--save-video` 才生成。核对变帧率输入时用帧号或原视频时间，OpenCV 写出的回看视频为固定帧率 |

批次状态为 error、interrupted 或遗留的 running 时，目录中的数据可能不完整。重新运行会创建新目录。真实接入使用同一把设备锁，网页、批量和 `run-pi.py` 之间同一时间只运行一个任务。直接调用旧二进制的外部软件仍需安排时段。个人录像和结果留在被 Git 忽略的 `data/local/` 和 `results/`。

## 演示版本与恢复

仓库标签 `demo-pi-20261118` 指向已验证的屏幕版本 `ee4efdb`。对照现场记录，原生部署标记为 `fe9f6cd`，屏幕更新标记为 `ee4efdb`。标签保存源代码，设备上的 systemd 配置和摄像头选择单独保留。当前设备上现成的正式目录是 `~/projects/cabin-display-20261118`，本次验证使用同级的 `cabin-team-tools-20261119`。

需要回到屏幕演示时，先停止正在运行的批量测试，保留现有发布目录。在 piadmin 会话执行以下命令。

```sh
systemctl --user cat cabin-display.service
systemctl --user start cabin-display.service
curl -fsS http://127.0.0.1:8766/ -o /dev/null
```

该设备的本地演示与云代理互斥。桌面浏览器在 **桌面用户 pi** 的会话中由 `systemctl --user start cabin-display-kiosk.service` 启动。网页选择 USB 摄像头和“位姿＋安全带”，点击开始。确认帧编号持续增加、最近一帧时间更新。摄像头拔插后重新点击开始，服务覆盖配置通过 `/dev/v4l/by-id/` 找到原设备。若需重建，从新的仓库目录检出标签，按 README 编译和生成示例输入；保存当前服务文件与摄像头覆盖配置后，再将服务指向通过检查的版本。

实机记录见[本次验证](validation/team-inference.md)。
