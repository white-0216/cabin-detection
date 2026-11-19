# 本地网页接口 v1

本文件是 `live-web/` 的字段/状态契约；不描述另一个云端网站。两种模式使用同一接口。示例帧见 `live-web/fixtures/frame.json`，其内容是合成数据。

## 服务与请求

默认 `http://127.0.0.1:8766`。模拟模式仅绑定回环地址；真实模式可绑定树莓派实际局域网 IP。没有登录/用户隔离，同一服务的浏览器共享一个本地会话，占用提示不是用户鉴权。默认不跨域；Host 必须匹配配置地址/localhost，POST Origin 必须匹配当前 Host。

所有 JSON 响应为 UTF-8、`Cache-Control: no-store`。POST 需要 `Content-Type: application/json`、JSON 对象、1–1024 字节正文。错误为 `{"error":"可读说明"}`：400 无效参数，403 模式/来源禁止，404 不存在，409 状态冲突，413 请求大小错误，415 内容类型错误，503 无法启动进程。控制请求不自动重试。

| 方法/路径 | 输入 | 行为 |
|---|---|---|
| GET `/api/live?since=<frame_key>` | since 可省略 | 返回当前快照；帧 key 未变则省略 frame |
| POST `/api/control` | action；start 可带 profile/source | start、pause、resume、stop；mock 额外支持 delete_result；成功返回快照 |
| POST `/api/mock` | scenario | mock 提供 idle、running、busy、completed、error 和下方四种检测场景。重置模拟会话，pi 返回 403 |

profile 为 `pose`/`full`，source 为 `camera`/`video`；start 缺省 pose/video。非法输入拒绝，不改变当前结果。运行时 start 返回 409，必须先 stop；切换输入不会自动重启。这是对旧网页“重新开始即抢占当前进程”的有意收紧。并发仲裁由 session 执行，不能仅靠禁用按钮。

## 快照

| 字段 | 含义 |
|---|---|
| api_version | 整数 1；前端遇到不支持的版本应明确报错 |
| mode | `pi` 真实推理 / `mock` 合成演示 |
| generation | 本服务进程内递增代次，开始/切场景/删除会更新；不是跨重启永久任务 ID |
| session_id | 每次服务会话实例生成的随机标识；与 generation 一起识别上下文，防止重启复用旧结果 |
| status | 见下方状态表 |
| profile、source | 当前会话模式/来源；mock 不会真的打开该来源 |
| occupied | null 或 `{name, external}`；external=true 仅为模拟他人占用 |
| capabilities | `{scenarios, delete_result}`；当前仅 mock 为 true |
| error | null 或原始故障原因；停止不抹掉原错误，重新开始/清空场景才重置 |
| has_result | 是否持有当前代次的最后一帧；不代表已保存视频 |
| frame_key | null 或不透明字符串 `session_id:generation:sequence`；客户端原样带回 since |
| frame | 有新帧时才出现；结构如下 |
| received_fps | 最近最多 30 帧接收速率，非核心模型 FPS；mock 是演示更新速度 |
| frame_age_s | 最近一帧距离现在的秒数，未收到时为 null；暂停/停止后继续变大 |
| cycle | 视频循环次数；未开始为 0，模拟通常为 1 |
| transport | pi 为 direct-pi，mock 为 mock |

页面将 `received_fps` 标为“后端输出”，另用最近 30 次不同帧画面提交的时间计算“网页更新”。后者是当前浏览器更新图片的速度，不是屏幕刷新率，也不是模型速度；暂停、停止、断线或新会话会清空这项统计。两者不同通常意味着浏览器没有显示每一份后端结果。

## 帧与检测字段

- `kind="frame"`、`sequence` 为本代次内的帧序列；`frame_id` 为从 0 起的源帧编号；`source_frames` 是源总帧数，未知时不据此造进度。
- `profile/source/cycle` 属于该帧；`processing_ms` 为核心处理毫秒数，不含完整采集、绘图、网络成本。
- pi 使用 `jpeg`：JPEG 原始字节的 base64，已包含检测绘制。mock 使用 `preview_url` 指向内置示意图并带 `synthetic=true`，不输出假 JPEG，不读摄像头。
- `ui_state.frame_id` 必须等于外层 frame_id。`target_count` 是检测目标数；`driver_present`、`codriver_present` 是分区内存在标记。
- `*_belt_status` 为 `fastened/unfastened/waist_only/unknown` 等原推理状态。UI 兼容旧别名，但新示例使用这些值。
- `*_age` 是年龄段字符串，`*_gender` 为 male/female/unknown；pose 未启用相关模型时显示“未启用”。
- `*_height_mm` 单位毫米，未知可为 null；`*_height_conf`、`*_bodytype_conf` 为置信值，不能当准确率；`*_bodytype_label` 为 P5/P50/P95/unknown。
- `codriver_abnormal` 为布尔；类型为 foot_on_dashboard/head_near_dashboard/foot_and_head 或 null。它是骨架规则提示，不等于已测得头距仪表台 20 cm。
- `codriver_babyseat_present`、`codriver_babyseat_dir`、`rear_passenger_count`、`rear_babyseat_count` 保留原实现含义。新机位的主副驾命名只是界面分区，未标定不能作可靠座位识别。
- 完整原始字段以 C++ `pipeline/src/ui_state.cpp` 的序列化为生产者依据；增减公共字段同步此文档、模拟样例与前端。

## 检测读数和事件 v1

新帧在原有 `ui_state` 旁增加 `observation_version: 1`、`observations` 和 `events`。已有客户端可继续读原字段。每个读数都有 `state` 和 `value`，必要时另附 `reason`。旧版服务缺少整个读数对象时，消费者应提示版本或按原字段显示。

| state | 如何理解 | 示例 |
|---|---|---|
| reported | 生产者有明确输出，false 和 0 都是有效值 | 目标数 0、安全带 unfastened、副驾 no_alert |
| no_target | 对应分区没有发布乘员或儿童座椅，属性无适用目标 | 空座的安全带值为 null |
| unknown | 缺字段、模型未给出结果或判断依据不足，值为 null | 有人但安全带 unknown。模拟遮挡给 simulated_occlusion |
| disabled | 当前 profile 关闭了该项，优先于判断区域是否有乘员 | pose 下年龄、性别、身高、体型和座椅朝向 |

| observations 字段 | 含义和边界 |
|---|---|
| target_count | 当前帧输出的所有检测目标数，可能包括儿童座椅、其他目标和误检。适合标为“检测目标数” |
| driver.present、codriver.present | 当前 UI 发布的前左、前右分区乘员存在状态。前排有跨帧确认和释放，计数与存在标记可能暂时不同步 |
| driver.belt_status、codriver.belt_status | 区域内发布的安全带状态。fastened 为已系，unfastened 为未系，waist_only 为仅系腰带。兼容生产者其他非空标签时保留原值 |
| codriver.danger | 已有规则触发时报告 foot_on_dashboard、head_near_dashboard 或 foot_and_head。报警但类型缺失时返回 unspecified_alert。无告警时为 no_alert，原因 visibility_unreported，真实接口尚未提供关节可见性，不能确认所有必需部位可见 |
| codriver.babyseat_present、codriver.babyseat_dir | 该区域儿童座椅存在，以及 full 模式下的朝向。原始分类映射为“前向”“后向”，未知保留 null |
| rear_passenger_count、rear_babyseat_count | 后排区域本帧的乘员目标数和儿童座椅目标数。单独左右座位和乘员身份尚无字段 |
| 两个前排分区的 age、gender、height_mm、bodytype_label | 只在 full 读取有效估计。身高单位毫米，体型为分位类别，unknown 或 null 对应 unknown。配套的 *_height_src/conf、*_bodytype_src/conf/features 仍可在 ui_state 核查估计来源、分数和有效特征数 |

模拟检测场景接受 multiple（三个乘员目标）、empty（无检测目标）、occluded（模拟右侧上身遮挡）、danger（右侧脚搭仪表台）。它们沿用 running 状态并可暂停、停止或换场景。`frame.synthetic=true` 标记合成输入。真实输出只能确认“结果未知”；代码不推断缺失原因为遮挡。

每条事件包含 schema_version、kind、frame_id、time_s、time_basis、source、profile、synthetic、field、state、value，以及可选 reason。kind 为 initial 或 change。字段以分区为单位，没有跨帧个人身份标识。网页计时从本会话首帧接收开始，time_basis 为 session_elapsed；视频循环重新发布初始值。事件随同帧返回，轮询只取最新帧，完整视频记录请用批量入口。批量的 video_pts 以输入视频首帧为零点。事件包含目标计数、座位存在、安全带、副驾规则和儿童座椅状态；年龄、性别和身体测量只留在帧级接口。事件没有共用的“可信度”分数。

[真实响应与事件样例](../examples/detection/) · [团队使用说明](team-inference.md)

## 状态、收尾与恢复

| 状态 | 允许操作 / 含义 |
|---|---|
| stopped | 初始空闲或已停止；允许 start，mock 可删除最后帧 |
| starting | 进程/模拟初始化；允许 stop，不允许再次 start/删除 |
| running | 正在接收帧；允许 pause/stop |
| paused | 保留最新帧，不增长模拟时间；允许 resume/stop |
| completed | 当前只由 mock 演练成功结束；最后帧已可读，允许 start/删除 |
| occupied | mock 演练他人使用；拒绝 start/stop/删除，通过场景切换释放 |
| error | 保存错误原因；可重新 start；mock 可删除其最后帧 |

真实示例视频循环运行直到 stop，摄像头持续运行；真实模式目前没有“单次完成录像下载”功能。mock 普通 start 约 0.6 秒后出帧、8.6 秒后完成，只有服务被查询/控制时推进；固定 running 场景持续演练直到手动停止/换场景。暂停期间不累计模拟进度。

真实适配器在 worker 退出并回收后才发布最终状态。stop 先请求正常退出，7 秒未退出则 terminate，再等 5 秒，必要时 kill 并 wait；前端控制请求超时为 20 秒。超时后查询当前快照，不自动重放 start。不存在排队或抢占接口。

删除只清 mock 当前帧、错误和内存状态并递增代次；重复删除安全。没有数据库、历史记录列表或实际录像删除。退出模拟服务即清空所有模拟状态。页面关闭不会停止服务或真实推理；要停止须点停止按钮或退出服务。刷新页面只查询当前状态，不自动开始。切换代次清掉旧指标/图片；迟到响应和图片解码完成也要核对代次。

## 请求示例

```json
{"action":"start","profile":"pose","source":"video"}
```

```json
{"scenario":"completed"}
```

```json
{"action":"delete_result"}
```
