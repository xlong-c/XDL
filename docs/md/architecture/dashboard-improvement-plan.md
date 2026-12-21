# Dashboard 改进路线图 (Dashboard Improvement Plan)

本文是 XDL Dashboard (训练控制台) 下一阶段改进的唯一规划事实源. 它承接 [dashboard-workflow-ir.md](dashboard-workflow-ir.md) 的跨层契约和 [roadmap.md](roadmap.md) 的框架级方向, 只覆盖 dashboard 自身.

## 负责什么

- 汇总 dashboard 当前能力盘点之后的缺口与改进项.
- 按 P0/P1/P2 分级, 每项给出目标, 改动面, 验收标准和风险边界.
- 给后续拆任务与排期提供统一对齐点.

## 不负责什么

- 不重复 README 的现状说明; 功能现状以 `dashboard/README.md` 与各源码目录为准.
- 不替代 issue 跟踪; 落地时每项拆成可执行 ticket 并回写本文状态.
- 不单独定义新的跨语言契约; 涉及 workflow IR / 事件协议的字段变化, 先改 [dashboard-workflow-ir.md](dashboard-workflow-ir.md) 再实现.

---

## 落地状态

| 条目 | 状态与验收边界 |
| --- | --- |
| D-P0-1 至 D-P0-4 | 已实现失败摘要, 冻结工作流重跑, 检查点删除, 日志与键盘交互. Chromium 夹具验证了 CPU 异常出现在运行详情, 键盘可选中三条运行并聚焦图表, 以及 10 万条 SQLite 日志可检索 (最多挂载 100 行, SSE 追加不打断定位). 本地检索基准不代表冷加载延迟或实际滚动帧率. |
| D-P1-1 至 D-P1-5 | 已实现实验摘要,队列位置与估时,健康告警,编辑历史与自动布局, 以及组件冒烟测试. 8 卡出队用真实调度逻辑和模拟资源验证; 告警用合成非有限指标及规则测试, 未做实体 GPU 高温/OOM 压测. |
| D-P2-1 至 D-P2-3 | 已实现预配 peer 的只读比较,tfevents 图像读取和受限模板编辑; histogram 按计划延后. |
| D-P2-4 | 已提供 `torchrun` 和 `accelerate` 的 opt-in NCCL 夹具; 尚未在具备双 NVIDIA GPU 的 Linux/WSL 机器运行, 不扩大承诺. 参见 [停机续跑验收](../usage/dashboard-restart-acceptance.md). |

## 实施前基线 (作为规划前提)

| 层 | 已具备 | 关键缺口 |
| --- | --- | --- |
| Go 后端 | SQLite WAL + rollup 三级预聚合, SSE 回放, 按卡互斥调度, Linux supervisor 托管续跑, tfevents 双源读写 | 无产物删除, 无告警规则, 队列位置未暴露, 单机假设 |
| Python worker | RecordBus 批量物化, checkpoint_steps, control_file, artifact_reporting | 失败诊断信息未结构化上报 |
| Preact 前端 | Overview/Projects/Scripts/Compare/Archive/Host/Workflow 七视图, uPlot 图表, 中英双语, 日夜主题 | 日志无检索, 编辑器无 undo, 组件零渲染测试 |
| 数据模型 | runs/events/metric_samples/metric_rollup/artifacts/projects/experiments/run_supervisors | artifacts 表无 size 列, 无 alerts/notifications 表 |

---

## P0 - 高频痛点, 低风险顺路补齐

### D-P0-1 失败诊断闭环 (failure digest + rerun 直达)

**问题:** run 失败后, 用户要在 Worker log 里手动翻 traceback; RESULT 列只有裸 `error_message`; 重跑入口藏在 Projects 深处.

**方案:**

- Python worker: 终态上报时附带 `failure_digest` - stderr 末尾 N 行 (默认 40), 首个异常类型 (正则匹配 `^[A-Za-z_.]+(Error|Exception)$`), 以及最后一条 batch 事件摘要; 写入 `run_state` 事件的 payload, 不改表结构.
- Go: `store.Run` 增加透传字段, `GET /api/runs/:id` 返回; 旧 run 无该字段时前端回退现有 error_message.
- 前端: Overview Facts 下方新增 "Failure digest" 折叠卡片 (等宽字体, 保留 ANSI 可选剥离); Run archive 行内加 `Rerun` 按钮, 复用既有 `POST /api/runs/:id/actions/rerun`.

**验收:** 人为构造一个抛异常的 CPU 合成 run, 面板首屏 (不滚日志) 能看到异常类型与 traceback 头部; 从 archive 一键重跑生成新 run 且 parent 关系正确.

**风险:** stderr 截断长度要限死, 防止超大 traceback 撑爆事件表; 不做日志全文入库.

### D-P0-2 Checkpoint 生命周期管理

**问题:** Artifacts 只能复制路径和恢复, 磁盘被 checkpoint 塞满时无处清理; artifacts 表没有文件大小, 无法回答"这个 run 占了多少盘".

**方案:**

- Go store: `artifacts` 表经 `ensureColumns` 增量加 `size_bytes INTEGER` 列; `RecordArtifact` 与 rescan 路径 stat 填充; `GET /api/runs/:id/artifacts` 返回逐文件 size 与总量.
- Go api: 新增 `DELETE /api/runs/:id/artifact/:path`, 严格约束: 仅限已结束 run, 路径解析后必须落在该 run output 目录内 (复用 `handleArtifactFile` 的同一套 containment 检查), 拒绝 checkpoint 正被排队中的 resume 引用 (查 pending queue). 二次确认由前端承担, 后端记录删除事件到 events.
- 前端 ArtifactPanel: checkpoint 行显示大小; best/last 语义标记 (从 ModelCheckpoint 命名约定 + metadata 推导, 推不出则不标); 删除按钮 + 确认对话框; 顶部总量汇总.

**验收:** 删除单个 checkpoint 后列表即时更新且磁盘释放; 对 running run 或删除 output 目录外路径的请求返回 4xx 且有 issues 明细; 老库迁移后 size 列为 NULL 时前端显示为未知而非 0.

**风险:** 这是 dashboard 第一个写删训练产物的端点, 必须 loopback-only 前提下再加路径 containment 双保险; 绝不按文件名模式批删.

### D-P0-3 Worker log 检索与级别过滤

**问题:** 长训练的日志只能线性滚动, 找 traceback / 找某 step 的 loss 打印很痛苦.

**方案:**

- 前端纯增量, 不动后端: Worker log 渲染窗口化 (虚拟列表或固定 tail), 加搜索框 (高亮命中 + 上/下跳转), 级别过滤 chip (ERROR/WARN 靠关键字着色, 不做后端语义分级).
- 下载完整日志: 复用 `GET /api/runs/:id/events?tail=logs`, 前端拼 Blob 下载; 若行数超限再加后端 raw 端点 (P0 内先评估现有端点是否够用).

**验收:** 10 万行日志夹具下滚动不掉帧, 搜索响应 <50ms; SSE 实时追加与搜索定位互不打断.

### D-P0-4 命令面板与键盘导航

**方案:** `Ctrl/Cmd+K` 命令面板 (切视图, 搜 run 名跳 Overview, 暂停/恢复聚焦 run); 矩阵行 j/k 导航, Enter 聚焦; 沿用现有 view/selectedRunId state, 新增一个全局 keybinding hook.

**验收:** 全键盘走完 "切 Compare → 选 3 个 run → 回车出图" 路径; 输入焦点在文本框时快捷键不误触发.

---

## P1 - 结构性增强

### D-P1-1 Experiment 聚合视图 (配置 diff + 指标趋势)

**问题:** "这次改动有没有效" 需要用户在 Compare 手工勾选对照; 实验页只有 run 列表.

**方案:**

- 后端: `GET /api/experiments/:id/summary` - 该实验全部 run 的 best/latest 指标矩阵 + manifest resolved_parameters 的两两 diff (键级, 值原样输出不解读).
- 前端: Projects 实验详情内嵌 summary tab: best metric 随修订号的迷你趋势 + "对比上一版" diff 表 (变更键高亮).

**验收:** 同实验两次不同 lr 的 run, diff 表准确列出 lr 差异与 latest/best 对照; 空实验不报错.

### D-P1-2 队列可视化与预估

**方案:** `queue.Manager` 暴露 `queue_position` 与基于历史吞吐的 estimated_start (粗粒度即可) 进 `/api/runs` 快照; 右栏工作队列渲染 "前面还有 K 个 / 预计 HH:MM 开卡"; 中期再做优先级字段 (schema 预留, UI 先只读).

**验收:** 8 卡场景排 5 个 2 卡任务, 面板显示的等待顺序与实际出队一致.

### D-P1-3 指标与健康告警

**方案:**

- Go 侧批事务落盘时顺手评估内置规则 (loss NaN/Inf, 温度 >= 阈值, 超过 M 秒无 step 推进, OOM 特征日志行), 规则阈值进 config.json (`alerts` 段, 缺省关闭除 NaN 外的全部).
- 命中写 `alert` 事件走既有 SSE; 前端顶栏铃铛 + 浏览器 Notification (需用户点一次授权); 告警历史复用 events 表, 不加新表.

**验收:** 注入 NaN loss 的合成 run 在 5s 内收到通知且 Overview 有告警横幅; 服务重启后历史告警仍可查.

### D-P1-4 Workflow editor: undo/redo 与自动布局

**方案:**

- 编辑器 reducer 已是纯函数式更新的话套一层 history 栈 (上限 100 步, Ctrl+Z / Ctrl+Shift+Z); 否则先在 state 管理层收口再套.
- 自动布局: 复用 `topologicalLayers` 分层结果 + barycenter 排序减少交叉, 一次性写回 node.position; 按钮放工具栏, 布局前提示可 undo.

**验收:** 拖 20 节点图 → 自动布局 → 连续撤销回到初始态; 草稿持久化 key 不变, 刷新后不丢.

### D-P1-5 前端组件冒烟测试

**方案:** 引入 @testing-library/preact + vitest (与现有 node --test 纯函数测试并存), 覆盖 RunMatrix, CompareWorkspace 选择流, ArtifactPanel 操作路由三类交互; CI 脚本 `pnpm run test` 串两套 runner.

**验收:** 三条主交互各至少 1 条用例; 故意破坏 props 契约能红.

---

## P2 - 中期方向

### D-P2-1 多机只读联邦观测

不做跨机调度. 允许 config 注册 `peers: [{name, url}]`, 前端聚合层把远端 `/api/runs` + metrics 只读合并进 Archive/Compare (标注来源徽标); 控制类操作一律禁用远端. 先把 Recordsource 契约扩展为远程 HTTP 实现, 上层视图理论上零改动.

### D-P2-2 tfevents 图片/histogram 读取

pseudo-run 支持 image summary 枚举与预览 (TB tensor plugin 的 PNG/JPEG 编码解析, 纯 Go); histogram 视需求排后. Compare 左栏 tfevents 源的 Artifacts 面板复用现有 PreviewGallery.

### D-P2-3 模板表单就地编辑

Projects 视图加 YAML 模板编辑 + dry-run 渲染 (复用 `/api/templates` 的解析路径加一个 validate-only 端点), 让非开发者调 allowlist 字段; 保存走热重载, 冲突沿用 `template_changed` 409 语义.

### D-P2-4 分布式路径补验收

对应 roadmap 的多 GPU 待验项: 真实多 rank (torchrun/accelerate + NCCL, >=2 卡) 停机续跑与进程组强杀验收; 完成后回写 dashboard-restart-acceptance.md 的承诺范围.

---

## 横切约束 (所有项共同遵守)

1. **契约先行**: 触及事件 payload / API 形状 / artifacts 列时, 先更新 [dashboard-workflow-ir.md](dashboard-workflow-ir.md) 或 README 的 API 清单, 再动代码.
2. **安全边界**: 新写端点 (尤其 D-P0-2 删除) 必须通过 loopback + 路径 containment 双重检查; 不把 `listen_addr` 放宽作为任何功能的解法.
3. **性能纪律**: 不在 metrics 批事务里做同步 IO (stat 可接受, 网络调用不可); 前端轮询沿用现有 5s/recent 节奏, 新功能优先搭 SSE 顺风车.
4. **兼容承诺**: 只对已验收的单卡路径承诺续跑语义 (见 dashboard/README.md 支持范围); 本计划的改动不得悄悄扩大承诺面.
5. **标点与测试**: 文档半角标点归一 (`XDL_PUNCT_PATHS=<path> python scripts/normalize_punctuation.py`); Go 改动跑 `go test ./...`, 前端跑 `pnpm run test`, 触及 e2e 面的用既有 Playwright 夹具补步骤.

## 建议排期

| 批次 | 内容 | 理由 |
| --- | --- | --- |
| 第 1 批 | D-P0-1, D-P0-3 | 纯增量, 零 schema 迁移, 日常痛点最直接 |
| 第 2 批 | D-P0-2, D-P0-4 | 首个删除端点需谨慎评审; 快捷键独立无依赖 |
| 第 3 批 | D-P1-2, D-P1-3 | 调度可见性 + 告警共享事件管道, 一起做省往返 |
| 第 4 批 | D-P1-1, D-P1-4, D-P1-5 | 实验闭环与编辑器体验, 测试并行铺 |
| 之后 | P2 各项按需 | D-P2-4 取决于可用多卡机器 |

## 关联页面

- [dashboard-workflow-ir.md](dashboard-workflow-ir.md): 跨语言契约事实源.
- [roadmap.md](roadmap.md): 框架级优化方向.
- [../../dashboard/README.md](../../../dashboard/README.md): 功能现状与运维说明.
- [../usage/dashboard-restart-acceptance.md](../usage/dashboard-restart-acceptance.md): 停机续跑验收与承诺边界.
