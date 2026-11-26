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

## 已知限制

- 无登录系统, 只允许 loopback/SSH 隧道访问; 公网暴露需外层认证与 TLS.
- batch 级 SSE 在 worker 队列压力下可丢弃, 断线回补以已提交 SQLite 的事件为准; 可靠事件 (生命周期, 验证, 产物) 不丢.
- 全程视图为降采样展示 (每序列 800 点), 训练原始历史完整留在 SQLite, 无自动清理; 主机遥测 system_samples 保留 7 天.
- CUDA 分支按默认开关跳过, 本轮验收覆盖 CPU + Chromium headless.
- 图片预览白名单 PNG/JPEG/WebP, 只允许读 run 输出目录内文件; 扫描上限 1,000 张.

## 后续建议 (非阻断)

1. 补一条 `view=overview` 超过 8 条序列返回 400 的显式测试 (实现已有, 现测试只覆盖非法序列名).
2. 浏览器验收依赖 Playwright 与 Chromium 版本对齐, 版本不一致时按 README 设置 `XDL_VIS_CHROMIUM`.
3. 长跑页面可考虑增加验证点密度提示与导出 CSV, 目前未实现.
