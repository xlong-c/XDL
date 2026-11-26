# Overview 多任务三层增强: run 矩阵 / overlay 对比 / 卡归属

日期: 2026-11-26. 状态: 已完成并验证 (前端 60 测试, 浏览器夹具连续三次通过, 8 卡 3 并发 run 双主题截图).
前提 (已确认): 对比实验为分卡并行 (GPU 设备集不相交), 调度层已支持 (deviceOwner 按卡互斥), 不改后端调度; CPU 单槽不动.

## 目标

1. 看全: active run 矩阵条 (全宽, 状态条与三列之间), 每 run 一行: 对比勾选 / 状态+名称 / 占卡色 chip / step-epoch 进度 / 最新 train_loss / best val / mini sparkline. 名称点击聚焦该 run.
2. 对比: 勾选 2-5 个 run 后中列切换为跨 run overlay: uPlot 多序列, 每 run 一色 (train 实线, val 点线), step 轴可切 epoch 对齐; 下方对比表 (占卡/步数/耗时/latest loss/best val loss/best val acc). 退出对比回到单 run 面板.
3. 归属: GPU 卡 owner 色 chip (runs[].devices 推导), 色与对比 run 色一致, 点击聚焦; 空闲卡 chip 置灰显示 idle.

## 设计约束

- 夹具钩子不变: .run-item 仅保留在右列 RunRail (矩阵行用 .matrix-row, 避免 strict-mode 双匹配); 默认路径 (未勾选对比) 渲染与现状完全一致.
- 配色共享: 新 run_colors.ts 导出双主题 8 色 palette (复用图表序列色族), 矩阵 chip / GPU owner chip / overlay 序列 / 对比表共用; 按 active runs 顺序索引取色.
- 数据面零后端改动: 矩阵与对比都用现有 GET /api/runs/:id/metrics (矩阵 view=recent 5s 轮询, 对比 view=overview 一次性+手动刷新); overlay 的 x 轴取各 run step 并集, 缺失补 null.
- 对比上限 5 (勾选第 6 个时拒绝并提示), 与用户场景一致.

## 文件

- 新 run_colors.ts: RUN_PALETTE Record<Theme, string[]>, runColor(index, theme).
- 新 run_matrix.tsx: RunMatrix 组件 + useRunMatrix hook (active runs 快照轮询) + 纯函数 sparkValues (降采样).
- 新 compare_panel.tsx: ComparePanel + 纯函数 buildOverlay (并集 x + null 填充 + epoch 对齐).
- main.tsx: compareIds 状态; 矩阵条插入; GpuTelemetry 增 runs/theme/onSelect props; 中列条件渲染 ComparePanel.
- gpu_telemetry.tsx: owner chip.
- styles.css: 矩阵条 / chip / 对比表 / overlay 头部样式 (双主题 token).
- 测试: run_matrix.test.ts (sparkValues), compare_panel.test.ts (buildOverlay 并集/null/epoch), run_colors 取色边界.
- 文档: dashboard/README.md 多任务章节; dashboard-feature-review.md 第 16 节; 多 run 截图 (矩阵/对比/双主题).

## 验证

- pnpm test/build; 浏览器验收夹具默认路径通过.
- 截图夹具: 8 卡服务注入 3 个 active run (devices [0,1],[2,3],[4,5]) + 各自长历史; 截矩阵态, 勾选 2-3 run 截对比态 (dark/light), 核对 owner chip 与序列同色.
- 半角检查; 临时夹具用后删除.