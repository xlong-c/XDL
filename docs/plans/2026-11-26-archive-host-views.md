# Run archive 与 Host signals 真实视图

日期: 2026-11-26. 状态: 已完成并验证 (前端 68 测试, Go 全量+夹具通过, archive/host 双主题截图).
来源: 用户确认选项 B (侧栏底部两锚点升级为真视图).

## 目标

1. Run archive 视图: 全量 run 表格. 状态过滤 + 模板过滤 + 名称搜索; 列头排序 (submitted/updated/step/name/status); 行内 Open 回 Overview 并聚焦该 run; 显示总数与过滤后计数.
2. Host signals 视图: live 卡 (CPU/RAM/DISK/PROC, 含 disk_io 与 network 速率, 后端已采集但前端从未渲染) + 历史曲线 (CPU%, 内存%, 磁盘 IO 读写, 网络收发), 窗口 60s/5m/30m/6h, min/avg/max 统计.
3. 侧栏两项改为视图切换按钮; 顶栏标题随视图变化; 控制台皮肤延续.

## 后端

- 新端点 GET /api/system/host-history?window=60s|5m|30m|6h (复用 gpuHistoryWindows 与 system_samples).
- 响应 fields: cpu_percent, memory_percent, disk_percent, disk_read, disk_write, net_sent, net_recv; 每字段 points [unix_ms, value] 降采样 <=240 + stats min/avg/max (原始样本).
- 测试: 窗口校验复用, 统计/降采样/缺字段跳过.

## 前端

- api.ts: SystemSnapshot 增 disk_io/network 类型; HostHistory 类型 + api.hostHistory.
- 新 run_archive.tsx: RunArchive + 纯函数 filterRuns/sortRuns (导出供测试).
- 新 host_signals.tsx: HostSignals + 纯函数 formatRate/pathFor (导出供测试); SVG 曲线与 GPU 卡风格一致.
- main.tsx: view 扩为 overview|workflow|archive|host; 侧栏锚点改按钮; 顶栏标题; 条件渲染.
- styles.css: archive 表格/过滤条, host 卡片/曲线网格 (双主题 token).
- 测试: filterRuns/sortRuns, formatRate/pathFor.

## 验证

- pnpm test/build; go test 全量; 浏览器夹具默认路径通过.
- 截图夹具: 8 卡 3 run + 含 disk_io/network 的 system_samples; 截 archive/host 双主题; 用后删除.
- 文档: README 视图章节, feature-review 第 17 节, 半角检查.

## 不做

- 归档删除/批量操作 (只读视图 + 聚焦跳转).
- 主机历史跨 7 天 (沿用 system_samples 保留策略).