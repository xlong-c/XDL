# Compare 工作区: TensorBoard 式只读实验对比

日期: 2026-11-26. 状态: 已完成并验证 (前端 78 测试, Go 全量+夹具, 工作区双主题截图含已结束 run).
定位 (用户明确): 面板只做记录读取器, 不管写入; 对比要快, 灵活, 类 TensorBoard.

## 目标

新侧栏视图 Compare (实验对比工作区), 与现有 inline overlay 并存 (后者保留为 active run 快速一瞥):

1. run 选择器: 全量 run (含 succeeded/failed/stopped), 搜索支持正则 (TB 式), 状态过滤, 勾选上限 8 (palette 容量), 每 run 色 chip, 全选/清空.
2. tag 选择: 所选 run available_series 并集, 多选 (默认 train_loss + val_loss 若存在), small-multiples 每 tag 一图.
3. 曲线控制: 平滑 slider 0-0.99 (debiased EMA, TB 式: 原始淡线 + 平滑实线), x 轴 step / epoch / relative(s) / wall(绝对时间), y 对数开关.
4. 对比表: run × 当前 tags 的 latest/best + 状态/占卡/步数/耗时.
5. CSV 导出: 当前轴 + 各 run 当前 tag 值 (平滑后), 客户端生成, 只读.
6. 入口: inline compare 头部 "Open workspace" 携带勾选; 侧栏 Compare 按钮.

## 数据面 (只读)

- 复用 GET /api/runs/:id/metrics?view=overview&series=... (服务端每序列 800 点降采样).
- MetricPoint 增 created_at (store 两处构造点补 sample.CreatedAt), 供 relative/wall 轴; 前端类型可选字段兼容旧测试.
- 客户端缓存 Map<runId|tagsKey, MetricSnapshot>, 勾选变化只补缺失; 并发 fetch + abort 过期.
- 零写入: 工作区不提交任何 action/submit.

## 文件

- 新 compare_workspace.tsx: 组件 + 纯函数 emaSmooth, axisValue, matchRuns(regex fallback), buildCsv.
- 新 compare_workspace.test.ts: 上述纯函数.
- api.ts: MetricPoint.created_at 可选.
- main.tsx: view 增 'compare'; 侧栏按钮; 顶栏标题; ComparePanel 增 onOpenWorkspace prop 携带 ids.
- styles.css: 工作区布局 (左选择器 280px, 右控制条 + 图网格 + 表).
- 文档: README, feature-review 18, 本计划.

## 验证

- pnpm test/build; go test 全量 (MetricPoint 增字段不破坏既有断言); 浏览器夹具默认路径.
- 截图夹具: 3 active + 1 succeeded run, 工作区勾选 3 run + 平滑 + relative 轴, 双主题.
- 半角检查; 单 commit (本轮不拆).