# 记录写入性能优化: 批事务 + WAL pragmas + 批量 flush

日期: 2026-11-26. 状态: 已完成并验证 (bench ~230x, runner/store/sink 单测, Go 全量+夹具时延界不变).
追加 (phase 1 记录总线): RecordBus + 延迟物化 + 回调消费者化已实施, 见第 21 节与 xdl/trainer/README; publish ~1µs, log 入队 ~8µs GPU 零 sync; 138 项 Python 回归 + 7 项新单测 + Go 全量 + 夹具通过.
问题 (用户反馈): logging/记录链路性能差. 基线审计: 每个 metrics 事件在 Go 侧 2 次 fsync commit (RecordEvent tx + UpdateProgress), 每条普通 log 行 1 次 commit; SQLite synchronous 默认 FULL; Python EventSink 每事件 flush 一次 pipe.

## 改动

1. store pragmas: synchronous=NORMAL (WAL 下应用崩溃不丢已提交数据, 仅 OS 崩溃丢最后事务), cache_size=-65536, temp_store=MEMORY, journal_size_limit=64MB.
2. store.RecordEventsBatch(ctx, events, progress): 单 tx 批量 insertEvent + insertMetricEvent + 每 run 一次进度 UPDATE (MAX 单调语义不变).
3. runner: unreliable 事件 (metrics/log) 进批处理器 (<=64 条或 <=50ms  flush), progress 折进同 tx; reliable 事件 (run_state/validation/artifact/worker_exit) 保持立即 commit + 立即 SSE, 验收时延不变. flush 失败回退逐条写. flusher 懒启动, 空闲 2s 退出 (测试无泄漏).
4. Python EventSink.run: 一次 drain 最多 256 条写完后单次 flush (协议不变).
5. 测试: store 批 tx 单测 + bench (单条 vs 批); runner 批处理单测 (reliable 立即/unreliable 500ms 内落盘且 SSE 收到); EventSink flush 计数单测.
6. 文档: README 性能章节, feature-review 20, 本计划.

## 验收

- go test 全量 + 浏览器夹具 (reliable 时延界不变);
- bench 给出单条 vs 批吞吐对比数字;
- worker pytest 通过; 前端零改动.

## 不做

- 不改训练侧 logging 回调语义; 不丢 reliable 事件; 不引入外部依赖.