# XDL Dashboard 功能状态评审

2026-11-26, 基线提交 `5057453` (feat(dashboard): 训练运行可视化). 本文按功能列出 dashboard 当前已实现的能力, 完成度与证据. 截图来自本机临时夹具服务: 真实 CPU worker (带验证与预览回调), 20,001 步长历史夹具, checkpoint 暂停夹具, Chromium headless 实测渲染, 非设计稿.

架构: Go 进程负责队列, GPU 互斥, SQLite 历史和 SSE; Python worker 调用 XDL 训练链路; 前端 Preact + TypeScript + uPlot. 启动与部署见 [dashboard/README.md](../../../dashboard/README.md), 指标与预览契约见 [dashboard-workflow-ir.md](../architecture/dashboard-workflow-ir.md).

## 功能总览

| # | 功能 | 状态 | 证据 |
| --- | --- | --- | --- |
| 1 | 运行队列与 Overview 总览 | 完成 | 截图 01/08, CPU E2E |
| 2 | 运行控制 (暂停/停止/保存暂停/强杀/续训) | 完成 | 截图 01/09, E2E checkpoint 恢复用例 |
| 3 | 训练指标图表 (batch/epoch/验证三粒度) | 完成 | 截图 02/04, 验收 A1/A3 |
| 4 | 验证摘要与验证状态 | 完成 | 截图 03/12, 验收 A2/C2 |
| 5 | 中间产物预览 (画廊/大图/同样本对比/重试) | 完成 | 截图 05/06, 验收 B1/B2 |
| 6 | 产物管理与 checkpoint 续训 | 完成 | 截图 09, 验收 B3 (含修复复验) |
| 7 | 长跑历史 (最近窗口/全程趋势/降采样) | 完成 | 截图 10/11, 验收 C1 |
| 8 | 断线重连与增量更新 | 完成 | 验收 C3 (三次离线恢复 < 1 s) |
| 9 | Worker 日志流 | 完成 | 截图 07 |
| 10 | 主机资源监控 | 完成 | 截图 13 |
| 11 | New run 模板表单与 GPU 选择 | 完成 | 截图 14, E2E 排队用例 |
| 12 | 工作流编辑器 (有类型 DAG) | 完成 | 截图 15, schema-v1/dag-runtime E2E |
| 13 | 旧数据兼容升级 | 完成 | 验收 A4, legacy 迁移测试 |
| 14 | 日间/夜间主题切换 | 完成 | 截图 16-22, 双主题浏览器实测 |

11 项验收标准 (A1-A4, B1-B3, C1-C4) 全部通过, 记录见 [实施计划第 9 节](../../plans/2026-11-26-dashboard-run-visualization.md).

## 1. 运行队列与 Overview 总览

左侧 Runs 队列按状态着色, 显示步数/epoch 和按全局微步计算的进度条; 恢复的子 run 标注 parent. 主区为选中 run 的指标, 验证摘要, 日志, Facts 与产物. 顶部为主机信号条.

![Overview 全貌, demo-live 运行中](assets/dashboard-review/01-overview-live.png)

![Runs 队列, 四种状态与进度条](assets/dashboard-review/08-runs-rail.png)

## 2. 运行控制

运行中提供 Pause (batch 边界生效), Save checkpoint and pause, Stop (安全边界) 与 Kill; `checkpoint_paused`/`stopped` 且仍有训练预算时顶部出现 Resume. 控制命令走 control 文件, worker 在安全边界响应.

![运行中控制按钮 (run 标题右侧: 暂停/保存暂停/停止/强杀)](assets/dashboard-review/01-overview-live.png)

## 3. 训练指标图表

`Training pulse` 默认显示 batch `train_loss` 折线和稀疏 `val_loss` 点. 同一 step 的 batch 值, epoch 均值和验证值按 `sample_kind` 分别入库, 互不覆盖. `Series` 展开后可勾选 epoch 均值, Accuracy, LR 等, 最多 8 条序列; Accuracy/LR 用独立纵轴.

![默认 batch loss + 验证 loss](assets/dashboard-review/02-training-pulse.png)

![勾选 epoch 均值后的双图例](assets/dashboard-review/04-series-chooser.png)

## 4. 验证摘要与验证状态

摘要展示每个验证指标的最新有效值与全程最佳值 (含 epoch/step); Loss 取最小, Accuracy 取最大, 平局取较早. 状态区分: 配置未知 (旧 run), 未配置, 等待首轮, 已完成但无标量, 已有结果. 仅推理采样的 run 不会产生伪造 `val_*`.

![运行中验证摘要](assets/dashboard-review/03-validation-summary.png)

![长历史全程最佳 (step 5000) 与最新 (step 20000)](assets/dashboard-review/12-history-validation.png)

## 5. 中间产物预览

预览任务写临时文件, 完成后原子重命名并报告 `artifact_ready`; 临时文件不进画廊. 缩略图显示 step/epoch/sample ID, 点击打开大图, 相同 `sample_id` 可并排对比不同 step. 加载失败保留文件名与复制路径并可重试; 旧任务图片走目录扫描, 元数据未知时显示占位.

![画廊: 三张已完成预览](assets/dashboard-review/05-preview-gallery.png)

![大图 + 同样本跨 step 对比](assets/dashboard-review/06-preview-compare.png)

实测通知到缩略图解码可见 196-207 ms (验收 B1, 目标 3 s).

## 6. 产物管理与 checkpoint 续训

Artifacts 列出 checkpoint 与图片, 支持复制路径, Refresh 重扫. 已结束且仍有预算的 checkpoint 可从列表或顶部 Resume 创建子 run, 继承父 run 关系; 达预算的 checkpoint 拒绝续训. 产物刷新保留 worker 记录的 checkpoint 路径 (含自定义目录), 图片扫描上限不影响 checkpoint 索引 (B3 修复).

![checkpoint 暂停 run: Resume 可用, 旧图元数据占位](assets/dashboard-review/09-artifacts-resume.png)

## 7. 长跑历史

`Recent` 为最近 2,000 个训练微步; `Full run` 覆盖全程, 支持 From/To step 与拖拽缩放. 每序列最多 800 点, 分桶保留首末点与有效极值. 20,001 步夹具降为 530 点, step 10,000 的尖峰完整保留; 验证摘要始终按全部精确验证记录计算, 不随窗口变化.

![最近窗口 18002-20001](assets/dashboard-review/10-history-recent.png)

![全程趋势, step 10000 尖峰保留](assets/dashboard-review/11-history-full.png)

## 8. 断线重连与增量更新

前端先取快照再从 `snapshot_event_id` 水位回放 SSE, `Last-Event-ID` 优先; 积压超过 1,000 条时服务端发 `resync_required`, 客户端重取快照. 普通重连也重读快照与产物索引. 实时点用 `setData` 增量更新, 保留用户缩放; 切换 run 释放旧订阅. 实测离线跨过 1,100 个事件后恢复耗时约 790 ms (验收 C3, 目标 5 s), 恢复后与刷新结果一致. 此功能无静态截图, 证据为浏览器夹具三轮实测.

## 9. Worker 日志流

stdout/stderr 经 SQLite + SSE 独立回补 (`?tail=logs`), 不占用指标通道; 慢浏览器不阻塞训练 (队列压力测试通过).

![Worker log 面板](assets/dashboard-review/07-worker-log.png)

## 10. 主机资源监控

CPU, 内存, 磁盘, 训练进程与 NVIDIA GPU 采样约 2 秒批量刷新, 走系统 SSE. GPU 信息来自 `nvidia-smi`; 无卡时显示无设备.

![Host signals 信号条](assets/dashboard-review/13-host-signals.png)

## 11. New run 模板表单

模板字段走 catalog allowlist, 数据路径限制在 `data_root` 内; 支持 Single process / torchrun / accelerate, 手动选择 GPU index, 同一 GPU 不被两个活动任务占用. 启动时按 XDL schema 校验.

![New run 弹窗: 真实模板 CIFAR-10 VGG 本地演示](assets/dashboard-review/14-new-run.png)

## 12. 工作流编辑器

有类型 DAG 画布: 装配图 (数据/模型/优化组件接线) 与训练步 (每批执行逻辑) 双层; 节点库按目录分组, 连线类型兼容校验, 一输入一来源 (multi 端口例外). `校验并排队` 依次执行本地结构校验 -> Python 语义预检 -> 固化不可变快照 -> 入队. 执行 profile 分 `schema-v1` 与 `dag-runtime`, 共用队列与控制通道. 草稿仅存浏览器 localStorage.

![插入标准训练图: 7 节点, 预检提示缺 val_loader](assets/dashboard-review/15-workflow-editor.png)

## 13. 旧数据兼容升级

增量 SQLite 迁移: 旧合并行标记 `legacy` 并保留原 ID/时间/数值, 旧 `val_*` 可见且标注来源; 无查询参数的旧指标接口保持合并视图. 旧 checkpoint 索引与路径保留. 迁移库重开成功 (验收 A4).

## 14. 日间/夜间主题切换

顶栏 Sun/Moon 按钮切换日间 (暖纸色) 与夜间 (石墨色) 主题, 两个视图共用一套语义 token: 夜间 Overview 与编辑器同族石墨底, 橙/青/绿强调色同色相提亮; 日间编辑器从固定深色改为暖纸色 + 橙色执行强调, 与 Overview 统一. 选择存 localStorage, 默认跟随系统, 首帧前应用防闪烁. uPlot 轴/网格/序列色分双套并随主题重建. 切换按钮带 `aria-pressed` 与描述性 `aria-label`.

![日间 Overview](assets/dashboard-review/16-theme-overview-light.png)

![夜间 Overview: 石墨底与提亮强调色](assets/dashboard-review/17-theme-overview-dark.png)

![夜间全程图表: 轴色与序列配色随主题重建](assets/dashboard-review/18-theme-chart-dark.png)

![日间编辑器: 暖纸色画布, 与 Overview 统一](assets/dashboard-review/21-theme-editor-light.png)

![夜间编辑器: 保留石墨画布身份](assets/dashboard-review/20-theme-editor-dark.png)

实测: 切换后 `data-theme` 与 localStorage 一致, 刷新后主题保留; 双主题下浏览器验收夹具全部通过. 顺带修复了 `.nav-item` 按钮缺省 background/border 导致夜间暴露 UA 默认按钮灰底的潜在问题.

## 15. Overview 控制台重构 + GPU 中长期历史 (1~8 卡)

按选型方案 C (见 [设计稿目录](assets/dashboard-overview-designs/README.md)) 重构 Overview: run 状态条 + 三列控制台 (左 GPU/主机, 中 run 头/Training pulse, 右 Facts/Artifacts/队列) + 全宽 Worker log, 数据统一等宽字体与角标盒线. GPU 遥测从一条横条升级为按卡面板: 块字符电平表 (利用率/显存), 温度/功耗 (>=80°C 琥珀), 利用率 sparkline 与 min/avg/max; 历史窗口 60s/5m/30m/6h 来自新端点 `GET /api/system/gpu-history` (system_samples 表, 每卡降采样 240 点, 统计用原始样本, 保留 7 天). 卡数自适应: 1-4 单列, 5-8 双列紧凑, >8 双列限高滚动.

![4 卡夜间: 单列宽行电平表与历史统计](assets/dashboard-review/24-console-4gpu-dark.png)

![8 卡夜间: 双列紧凑卡无溢出, 超温卡琥珀告警](assets/dashboard-review/25-console-8gpu-dark.png)

![4 卡日间: 暖纸色下电平表与角标盒线](assets/dashboard-review/26-console-4gpu-light.png)

![1 卡夜间: 单卡宽行与空余列布局](assets/dashboard-review/23-console-1gpu-dark.png)

实测: 1/4/8 卡双主题截图无溢出错位; 前端 54 项测试 (含 gpu_telemetry 9 项) 与构建通过; Go 全量测试通过; 浏览器验收夹具在重构后连续通过 (验证 25-59 ms, 预览 ~200 ms, 重连 ~789 ms), 既有类名/testid/aria-label 全部保留.

## 16. 多任务并行: run 矩阵 / 跨 run 对比 / 卡归属

调度层本就按卡互斥支持不相交并行 (CPU 单槽串行, `max_parallel_runs` 默认不限), 缺的是面板呈现. 本轮补三层: 全宽 active run 矩阵 (勾选/占卡 chip/进度/最新 loss/best val/sparkline, 5s 轮询); 勾选 2-5 run 进入跨 run overlay (step/epoch 对齐, 并集补 null, train 实线 val 点线, 对比表); GPU 卡 owner chip 与 run 色同源, 点击聚焦, 空闲卡 idle. 配色单一来源 run_colors.ts (矩阵 chip / owner chip / overlay 序列 / 对比表共用). 默认路径 (未勾选) 渲染不变, 夹具钩子保留 (.run-item 仅在右列队列).

![3 并发 run 矩阵与 8 卡归属 (夜间)](assets/dashboard-review/29-multirun-matrix-dark.png)

![3 run overlay 对比与对比表 (夜间)](assets/dashboard-review/30-multirun-compare-dark.png)

![对比模式日间主题](assets/dashboard-review/30-multirun-compare-light.png)

实测: 8 卡 3 并发 run (2+2+2) 截图核对矩阵/归属/对比同色; 前端 60 项测试 (含 buildOverlay 并集/null/epoch 与 sparkValues 降采样) 与构建通过; 浏览器验收夹具默认路径通过.

## 17. Run archive 与 Host signals 真实视图

侧栏底部两项原为锚点快捷方式 (滚到队列/HOST 盒), 名字承诺大于实际. 本轮升级为真视图: Run archive = 全量 run 表格 (状态/模板过滤, 名称/id 搜索, 五列排序, Open 回 Overview 聚焦); Host signals = 主机详情 (六张 live 卡含此前未渲染的 disk_io/network 速率 + 四组历史曲线, 新端点 system/host-history 复用 system_samples, 降采样 240 点 + min/avg/max). 侧栏改视图切换按钮, 顶栏标题随视图变化, 控制台皮肤延续.

![Run archive 表格与过滤条 (夜间)](assets/dashboard-review/32-archive-dark.png)

![Host signals: live 卡与磁盘/网络历史曲线 (夜间)](assets/dashboard-review/34-host-dark.png)

![Host signals 日间主题](assets/dashboard-review/34-host-light.png)

实测: 4 run (3 active + 1 succeeded) 归档过滤/排序核对; 主机历史含 disk_io/network 种子数据双主题截图无溢出; 前端 68 项测试 (filterRuns/sortRuns/formatRate/pathFor) 与构建通过; Go 全量与浏览器夹具通过.

## 18. Compare 工作区: TensorBoard 式只读实验对比

定位: 面板只做记录读取器 (写入归训练侧), 对比要快且灵活. 新侧栏 Compare 视图: 全量 run 选择器 (含已结束, 正则搜索 + 状态过滤, 上限 8, 色 chip); tag 并集多选 small-multiples; 平滑 slider (debiased EMA, 原始淡线 + 平滑实线); x 轴 step/epoch/relative/wall; y 对数; 每图 CSV 导出; run × tag last/best 对比表. 数据面零写入: 复用 overview metrics 端点 (服务端 800 点/序列降采样), MetricPoint 增 created_at 供时间轴, 客户端 run+tags 缓存只补缺失. inline overlay 保留并经 Workspace 按钮携带勾选互通.

![Compare 工作区: 3 run (含已结束) relative 轴 + 平滑 (夜间)](assets/dashboard-review/36-compare-workspace-dark.png)

![Compare 工作区日间主题](assets/dashboard-review/36-compare-workspace-light.png)

实测: 4 run (3 active + 1 succeeded) 勾选 3 run 双主题截图核对; 前端 78 项测试 (emaSmooth/axisValue/matchRuns 正则回退/buildCsv) 与构建通过; Go 全量与浏览器夹具通过.

## 19. TensorBoard tfevents 第二记录源 (Go 原生只读)

Compare 工作区增记录源切换 native/tfevents: 输入白名单 (config tb_roots) 内 logdir 后 Load, 子目录按 TB 惯例当 run. 新包 internal/tbreader 纯 Go 解析 TFRecord 帧 (masked CRC32C 双校验) + protobuf Event 最小 wire 解码, 支持 TB1 simple_value 与 TB2 tensor scalars (float_val/tensor_content/double_val), 零 tensorboard 依赖; 每 tag 降采样 800, 按 mtime 缓存. 端点 tb/runs 与 tb/snapshot (trends 对齐 MetricSnapshot 子集, created_at=wall_time). pseudo-run started_at=最早 wall_time 供 relative 轴; 平滑/轴/对数/CSV/表全部复用. 仍只读: 不写训练记录.

![tfevents 源: 两个 TB run 同图对比 (夜间)](assets/dashboard-review/37-compare-tfevents-dark.png)

![tfevents 源日间主题](assets/dashboard-review/37-compare-tfevents-light.png)

实测: tbreader 单测 (手工 tfevents 帧: simple/tensor 两种, CRC 坏帧拒绝, 降采样, logdir 自身单 run) + API 白名单/快照形状测试通过; 前端 80 项测试 (含 tbToRuns) 与构建通过; Go 全量与浏览器夹具通过; 双 run logdir 双主题截图核对.

## 20. 记录写入性能优化 (批事务 + WAL pragmas + 批量 flush)

基线: 每 metrics 事件 2 次 fsync commit + 每 log 行 1 次, synchronous=FULL, Python 每事件 flush. 优化: WAL+synchronous=NORMAL 等 pragmas; unreliable 事件批事务 (<=64 条/<=50ms, 进度折同 tx, 失败回退逐条); reliable 事件立即路径不变; EventSink 每 drain 单次 flush. 新增 runner 批处理单测 (reliable 立即/unreliable 批窗口落盘+SSE+进度折叠), store 批 tx bench, sink flush 计数单测; Go 全量与浏览器夹具通过, 夹具时延界不变 (validation 28-52 ms). 数字纠正见 22: 本节早期 "批 ~0.66 µs/事件" 为 bench ns/op 口径误读 (实为每事件), 且当时驱动为 modernc 纯 Go 实现.

## 21. 训练侧记录总线 (RecordBus) 与回调消费者化

记录一次,物化一次,多消费者: CoreModel.log 入队 (Tensor 延迟物化, batch 边界单次 GPU sync), RecordBus 成批分发; DashboardCallback/ConsoleRenderer/TB/W&B 全部改为总线消费者, 各自提取指标的重复劳动消除; LoggingCallback 每步 loguru 路径退役 (121 µs/条). reliable 事件立即路径与面板时延界不变. 实测 publish ~1 µs/条, log(tensor) 入队 ~8 µs (GPU 零 sync). 新增 tests/trainer/test_records.py 7 项 (批序/丢帧/reliable/订阅者隔离/单次 sync/渲染限频/flush 时延); callbacks+trainer+worker 138 项回归通过; Go 全量与浏览器夹具通过.

## 22. 阶段 2: rollup 预聚合 + mattn 驱动 + tfevents 导出 + RecordSource 契约

写路径: 驱动换 mattn/go-sqlite3 (cgo). 排查发现 modernc 纯 Go 驱动逐语句 prepare/exec 15-40 µs 是写主成本 (早期 "0.66 µs/事件" 为 ns/op 口径误读, 实为每事件 ~42 µs); 换驱动 + events/samples/rollup 语句 Store 级缓存 + 批上限 64→256 后: 单条 ~160 µs/事件, 64 批 ~22 µs/事件, 256 批 + rollup ~9.9 µs/事件 (主项为每批一次 WAL commit fsync, 50ms 窗口保时延界).

读路径: `metric_rollup` 三级固定桶 (64/1024/16384), 批内 Go 聚合后每桶一条增量合并 (count/sum 累加, min/max 带真实 min_step/max_step); overview 选 <=1600 桶的级, 300k step 历史 ~1.0 ms, 与历史长度无关 (旧全扫 120k 行 ~96 ms 且线性涨). 端点取原始首末样本, 极值带真实 step, 包络语义不变; 旧 run 首读一次性回填, 与活写并发安全. 伴读干扰随之下降: rollup 读只扫 <=1600 桶, 不再长扫 raw.

导出与契约: `GET /api/runs/{id}/export/tfevents` 流式导出标量为 TFRecord 帧 (masked CRC32C), tbreader 可回读 (往返单测: 100 点 step/value/wall 全核对; 尾截断容忍, 中部损坏报错); `RecordSource` 接口统一 native/tfevents 只读源 (Series + Trends), 两实现单测.

实测: store 新增 rollup 聚合核对/回填/级选择单测 + 256 批与 300k overview bench; api 导出往返与契约单测; Go 全量通过; 浏览器夹具通过 (16s, 时延界不变). 迁移: 旧库原地加列加索引 (索引在列迁移后创建), legacy 迁移单测通过.

## 23. XDL 侧原生 tfevents 写入 (回调回退, 无 tensorboard 依赖)

阶段 2 的 tfevents 能力实装到训练侧: 新增 `xdl/utils/tfevents.py` (纯 Python TFRecord 帧 + masked CRC32C + Event protobuf 标量编码, 缓冲 flush, 接口对齐 SummaryWriter 的 scalars 子集). `TensorBoardCallback` 仍是总线消费者 (callback 接入点不变): 有 tensorboard 包走 SummaryWriter (全功能), 无包回退原生 writer (仅标量; hparams 写为 `hparams/` 标量保数据, text/graph 跳过), 不再静默禁用. 写侧不新增记录种类, rollup/导出/RecordSource 均在 dashboard 读侧, 训练链路零改动.

实测: tests/utils/test_tfevents.py 6 项 (CRC32C 标准向量, 100 点往返, flush 阈值 IO, closed 拒绝, 字段布局, 回调总线消费回退); 跨语言核对: Go tbreader 回读 Python 产物 50 点 step/value/wall 全一致; callbacks+trainer+utils 126 项回归通过; ruff check/format 通过.

## 24. 真数据试用: Kvasir-SEG polyp 分割全功能实测

数据: F:\dataset\polyp (WSL /mnt/f/dataset/polyp, 748MB; TrainDataset 1450 张 384x288 + 同名 masks, TestDataset 五子集). 经 data/polyp 软链入 data/ (不入库). 新增: 注册模型 UNet (xdl/model/segment/unet.py), 任务 UNetSegmentationTask (example_tasks, 手动优化 + IoU/Dice + save_preview 三联图), 配置 config/polyp_seg_dashboard.yaml, 模板 polyp-seg-unet (CPU 可跑). 三个真 run: polyp-baseline (CPU, 3 epoch, 546 step, val Dice 0.695 / IoU 0.581), polyp-lr3e-3 (CPU 对照), polyp-gpu (GPU0, 2 epoch 182 step, ~40s, 与 CPU run 并行验证设备槽独立).

好用 (实测确认): 提交->队列->worker->SSE->曲线全链路真数据跑通; pause/resume 批边界生效 (PAUSED->RUNNING); checkpoint epoch_1 22MB 列产物 + copy path; 预览图 6 张/ run, 对话框放大可用; worker log 实时 (含 cuda 设备行); Host 六卡 + 四历史图 min/avg/max; GPU 卡真实设备 (CPU run 时 idle 态正确); Compare 平滑/轴/log/CSV/对比表 LAST-BEST 全可用; 导出 /export/tfevents 真 run 118KB, tbreader 回读 7 tag (549 train + 3 val 点) 全核对; 队列 CPU/GPU 并行语义正确; ETA/进度条/facts 面板信息完整.

发现并修复的缺陷:
1. 模板 catalog 启动时加载, 改模板必须重启 server (无热重载) - 试用中被迫重启 3 次. 后续已支持按请求刷新, 失败时沿用上一版.
2. 模板字段 type 只认 string/integer/number/boolean/data_directory, 写 int/float 报 unsupported (报错信息清楚, 但文档未列合法值) - 模板 yaml 已改合法值.
3. data_directory 类型字段值会拼 DataRoot, 与配置里 cwd 相对语义冲突导致路径 doubling (data/data) - 试用时改用 string, 后续恢复为 data_directory, 默认值为相对 data_root 的 polyp.
4. build_template_config 的 OmegaConf.select 提前触发插值解析, 含 xdl 插值的模板在 override 校验时崩 (InterpolationKeyError) - 修: select 加 throw_on_resolution_failure=False (config_builder.py), 插值留到最终 load 注入 context 后解析.
5. 模板 source config 必须显式定义全部 system override 路径 (logging.enable_wandb 等), 缺键报 "Template does not define system path" - 配置补齐; 报错清楚但模板作者易踩.
6. tb_roots 相对路径基准是进程 cwd 而非 ProjectRoot (与其他路径不一致) - 修: config.resolve 统一按 ProjectRoot 解析 + 单测.
7. Compare "Select visible" 会把 0 步 failed run 全选进图例 (8 槽灌满空曲线) - 修: selectable() 只选有记录或活着的 run + 单测.
8. 同名 run (多次失败重试) 在列表/图例/表格无法区分 - 修: displayLabel() 同名加短 id + 单测.
9. 控制台 val 稀疏曲线 width=0 只画点, epoch 级验证趋势几乎不可见 - 修: width 1.6 + spanGaps true (与工作区一致).
10. composer 模态不响应 Escape, 只能点 Close - 后续已支持 Escape 关闭并恢复焦点.
11. 0/255 二值 mask 与 transform 类别 id 约定冲突 (CE target 255 越界) - 任务边界显式 (mask>0).long(), 不改框架 transform 约定.
12. index.html 内联 theme 预paint脚本被 CSP script-src 'self' 拦截 (每次加载 console error, 防闪失效) - 修: 移为 public/theme-boot.js 外部文件 (CSP 不变), 复测 console error 清零.
13. selectable() 初版漏掉 tfevents pseudo-run (status=tfevents, last_step=0) 导致 tfevents 源 Select visible 选不中 - 修: 状态白名单加 tfevents + 单测.
14. tfevents 源默认 tag 只认 native 名 (train_loss/val_loss), 落空后 0 图表; 回退取字母序前两个又选中 hparams 常量列 - 修: defaultTagsFor() 优先 native 名, 次选含 loss 的 tag, 再回退前两个; 切源重置用户 tag 选择 + 单测.

实测数字: GPU run 182 step ~40s vs CPU 546 step ~5m50s (对比表 DURATION 列直接可见); 预览/检查点/导出均真产物; 前端 83 项测试 + Go 全量 + Python 139 项回归通过; 截图 38-54 存 assets/dashboard-review/.

## 试用后的交互修复

- New run 每次打开时重新获取模板. 表单版本已过期时, 提交返回 HTTP 409, 重新打开可加载新版本.
- Compare 每张图按 run 只显示一个图例项. 悬停可查看原始值和平滑值, 点击可同时切换该 run 的两条曲线.

## 已知限制

- 无登录系统, 只允许 loopback/SSH 隧道访问; 公网暴露需外层认证与 TLS.
- batch 级 SSE 在 worker 队列压力下可丢弃, 断线回补以已提交 SQLite 的事件为准; 可靠事件 (生命周期, 验证, 产物) 不丢.
- 全程视图为降采样展示 (每序列 800 点, rollup 预聚合常数级读取), 训练原始历史完整留在 SQLite, 无自动清理; 主机遥测 system_samples 保留 7 天.
- cgo 驱动 (mattn) 要求构建机有 C 工具链; 无 cgo 的交叉编译目标需另行评估驱动.
- 模板字段 type 支持 string/integer/number/boolean/data_directory. data_directory 相对 data_root, 外部软链目标需要 data_roots 授权. 该字段校验目录入口, 训练进程的文件访问由服务用户的系统权限控制.
- 后端按请求刷新 catalog, 字段定义和源配置, 全服务每秒最多尝试一次. 解析失败保留上一版. 新提交固定自己的源配置, 升级前已排队的旧 manifest 仍使用其中记录的路径.
- 模板 source config 需显式定义全部 system override 路径 (runtime.output_dir, logging.*, checkpoint.dirpath/save_last 等).
- CUDA 分支按默认开关跳过, 本轮验收覆盖 CPU + Chromium headless.
- 图片预览白名单 PNG/JPEG/WebP, 只允许读 run 输出目录内文件; 扫描上限 1,000 张.

## 后续建议 (非阻断)

1. 补一条 `view=overview` 超过 8 条序列返回 400 的显式测试 (实现已有, 现测试只覆盖非法序列名).
2. 浏览器验收依赖 Playwright 与 Chromium 版本对齐, 版本不一致时按 README 设置 `XDL_VIS_CHROMIUM`.
3. 长跑页面可考虑增加验证点密度提示与导出 CSV, 目前未实现.
