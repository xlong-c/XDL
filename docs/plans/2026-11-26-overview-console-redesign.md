# Overview 控制台重构 + GPU 中长期历史 (1~8 卡自适应)

日期: 2026-11-26. 状态: 已完成并验证 (前端 54 测试, Go 全量, 浏览器夹具, 1/4/8 卡双主题截图).
选型来源: docs/md/usage/assets/dashboard-overview-designs/ 方案 C (控制台), 用户确认.

## 目标

1. Overview 重构为方案 C 控制台布局: 全等宽数据字体, 角标盒线面板, 左列设备/队列, 中列训练曲线, 右列记录/产物, 底部全宽日志.
2. GPU 中长期历史: 窗口 60s / 5m / 30m / 6h, 每卡利用率 sparkline + min/avg/max 统计, 温度峰值.
3. 1~8 卡自适应: 1-4 卡单列宽行, 5-8 卡双列紧凑卡, >8 卡双列限高滚动 (防御).
4. 保持现有功能与浏览器验收夹具 (TestRunVisualizationBrowserFixture) 全部断言通过.

## 数据面事实

- system_samples 表已每 SystemInterval (默认 2s) 落盘完整 payload (含 gpus 数组), 跨重启保留; 现无清理.
- per-GPU 字段已有: index, utilization, memory_used_mib, memory_total_mib, temperature_c, power_w (internal/system/nvidia_provider.go).
- 不新增训练侧指标; 吞吐/进程-rank 映射等无事实源的字段不做假数据.

## 后端改动

1. store: ListSystemSamples(ctx, since, limit) 按 created_at 升序; PruneSystemSamples(ctx, before); migrate 增加 idx_system_samples_created 索引.
2. api: GET /api/system/gpu-history?window=60s|5m|30m|6h (默认 5m, 非法值 400).
   - 读窗口内 samples (上限 20000 行), 提取 gpus, 按 index 聚合.
   - 每卡降采样到 <=240 点 (桶均值), 点格式 [unix_ms, util, mem_used_mib, temp_c, power_w].
   - stats 用原始样本计算: util/temp/power/mem 的 min/avg/max.
   - 响应: {window, from, to, sample_count, gpus: [{index, points, stats}]}.
3. StartSystemStream: 每 256 个样本清理一次 system_samples, 保留 7 天.
4. 测试: store 列表/清理; api 窗口校验/降采样上限/统计正确/无 GPU 空响应.

## 前端改动

1. api.ts: GpuHistory 类型 + api.gpuHistory(window).
2. 新 gpu_telemetry.tsx: GpuTelemetry 组件.
   - live gpus 来自 system stream; 历史按窗口定时重取 (60s→5s, 5m→15s, 30m→60s, 6h→120s).
   - 窗口 segmented 按钮 (aria-pressed); 每卡: 块字符电平表 (█/░) 利用率 + 显存, 温度/功耗 (超温琥珀), 历史 sparkline + util min/avg/max.
   - 自适应: data-count 1-4 单列 22 段表; 5-8 双列 14 段表; >8 双列限高滚动.
   - 无样本: 空态提示, 不渲染假卡.
   - 纯函数导出供测试: meterSegments, gpuLayoutClass, sparkPath.
3. main.tsx Overview 重组:
   - console-status 条: 选中 run 名/状态/epoch/step 进度/devices/elapsed/ETA (ETA 仅 running 且 total>0 时由进度推导).
   - console-grid: 左列 GpuTelemetry + HostBox (id=system) + RunRail (id=runs); RunPanels 输出中列 (RunHeader + RunMetricsPanel) 与右列 (RunFacts + ArtifactPanel), LogPanel 跨全宽.
   - 删除旧 signal-strip / workspace-grid / SignalCard; 保留全部既有类名, testid, aria-label, 按钮文案 (夹具依赖).
4. styles.css: 追加 .console 作用域控制台皮肤 (角标盒线, 等宽数据, 块表, 双主题 token); 窄屏 (<1100px) 单列堆叠.
5. gpu_telemetry.test.ts: 纯函数用例.
6. dashboard/README.md: 新 Overview 布局, gpu-history 端点, 窗口与保留策略.

## 验证

- pnpm run test && pnpm run build; go build ./... && go test ./...
- 浏览器验收夹具连续通过 (XDL_DASHBOARD_VISUALIZATION_BROWSER=1).
- 临时截图夹具 (fake GPU provider 注入 1/4/8 卡 +  seeded system_samples): 双主题截图核对无溢出/错位, 用后删除.
- 半角符号检查.

## 不做

- 吞吐 img/s, rank↔PID 映射 (无事实源).
- 历史跨 7 天保留 (清理策略).
- Workflow editor 布局不动.