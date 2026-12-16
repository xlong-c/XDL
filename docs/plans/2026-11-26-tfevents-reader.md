# tfevents 第二记录源 (Go 原生只读解析)

日期: 2026-11-26. 状态: 已完成并验证 (tbreader+API 单测, 前端 80 测试, Go 全量+夹具, tfevents 源双主题截图).
用户确认: 做, Go 原生解析. 定位不变: 面板只读记录, tfevents 是第二种记录源.

## 后端

- 新包 internal/tbreader: TFRecord 帧 (8B LE 长度 + 4B masked CRC32C + payload + 4B CRC), protobuf Event 最小 wire 解码 (wall_time=1 double, step=2 varint, summary=5; Summary.Value tag=1, simple_value=2 fixed32, tensor=8; TensorProto float_val=6 packed / tensor_content=4 / double_val=7; plugin_data=9 scalars).
- ReadDir(dir, maxPoints): logdir 子目录 = run (TB 惯例), dir 自身含 event 文件时视为单 run; 每 tag 排序 + 降采样 <=800; CRC 校验失败拒帧.
- config: tb_roots 白名单 ([]string, 默认空 = 禁用).
- 端点: GET /api/tb/runs?dir= (run 名 + tags + 计数), GET /api/tb/snapshot?dir=&runs=&tags= (trends 形状对齐 MetricSnapshot 子集, sample_kind=legacy, created_at=wall_time). dir 必须在白名单内; 解析结果按 dir+最新 mtime 内存缓存.
- 测试: 手工构造 tfevents 帧 (simple_value 与 tensor scalars 两种), 双 run 目录, CRC 坏帧拒绝, 降采样上限, 白名单拒绝.

## 前端

- api.ts: tbRuns/tbSnapshot + 类型.
- CompareWorkspace: 记录源切换 native / tfevents; tfevents 模式: dir 输入 + Load, run 选择器列 tb runs, pseudo-Run (started_at=该 run 最早 wall_time 供 relative 轴, status='tfevents', devices=[]); 图/表/CSV/平滑/轴全部复用; native 路径不变.
- 纯函数 tbToRuns 导出供测试.
- 测试: tbToRuns 映射 (relative 起点/wall/step/状态).

## 验证

- pnpm test/build; go test 全量; 浏览器夹具默认路径.
- 截图夹具: 手工写 tfevents 双 run 目录 + tb_roots 配置; 工作区 tfevents 源双主题截图 (37-*).
- 文档: README (tfevents 章节 + tb_roots), review 19, 本计划; 半角; 单 commit 待用户指示.